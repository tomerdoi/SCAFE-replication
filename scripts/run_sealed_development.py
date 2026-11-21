"""Paired development-only runner. A trusted registry hash is an external gate.

The registry is not admission evidence merely because this program accepts it.
It must be separately frozen from qualified development inputs/execution
receipts. Never generate its pins from a submitted prediction certificate.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import stat
import statistics
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evidence.compiler_bound_certificate import CompilerPins,Question
from src.evidence.sealed_development_batch import DevelopmentQuery,TrustedBuild,run_development_batch
from src.evidence.development_methods import DevelopmentMethod,SourceChanged


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_bounded(path, maximum):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, 'rb') as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError('Require a regular pinned artifact')
        raw = stream.read(maximum+1)
        if len(raw)>maximum:
            raise ValueError('Pinned artifact exceeds declared size bound')
        return raw


class FragmentReader:
    def __init__(self,projects):
        self.projects=projects
        self.last_read_bytes=None

    def __call__(self,query,resolution):
        p=self.projects[query.project_id]
        root=Path(p['root']).resolve(strict=True)
        path=(root/resolution.source_path).resolve(strict=True)
        if not path.is_relative_to(root) or resolution.source_path not in p['source_hashes']:
            raise ValueError('Fragment outside qualified source closure')
        raw=read_bounded(path,25*1024*1024)
        self.last_read_bytes=len(raw)
        if sha(raw)!=p['source_hashes'][resolution.source_path]:
            raise SourceChanged('Certificate source changed')
        return raw[resolution.declaration_start:resolution.declaration_end]


def run(registry_path,expected_sha,output):
    raw=read_bounded(registry_path,8*1024*1024)
    if len(raw)>8*1024*1024 or sha(raw)!=expected_sha:
        raise ValueError('Unbound or oversized trusted development registry')
    registry=json.loads(raw)
    if registry.get('schema')!='scafe.trusted_development_registry.v1':
        raise ValueError('Unknown registry schema')
    projects=registry['projects']
    if not 0<len(projects)<=7 or any(p.get('role')!='development' for p in projects.values()):
        raise ValueError('One to seven fixed development projects required')
    for p in projects.values():
        if not 0<len(p['source_hashes'])<=250:
            raise ValueError('Project closure exceeds fixed source budget')
    queries=[]
    for row in registry['queries']:
        if row['project_id'] not in projects or row['build_id']!=row['project_id']:
            raise ValueError('Query/project/build mismatch')
        queries.append(DevelopmentQuery(row['query_id'],row['project_id'],row['build_id'],
                                       row['role'],Question(**row['question'])))
    output.mkdir(exist_ok=False)
    def loader(build_id):
        p=projects[build_id]
        return TrustedBuild(CompilerPins(**p['trusted_build']),
                            read_bounded(Path(p['input_path']),32*1024*1024),
                            read_bounded(Path(p['output_path']),64*1024*1024))
    summaries={}
    for mode in ['cold','warm']:
        destination=output/mode
        destination.mkdir()
        methods={name:DevelopmentMethod(name,projects,warm=mode=='warm') for name in
                 ['file_only','selected','on_demand_traversal','bm25']}
        wall,cpu=time.perf_counter_ns(),time.process_time_ns()
        audit=run_development_batch(queries,methods,expected_sha,loader,
                                    FragmentReader(projects),destination)
        total={'wall_ns':time.perf_counter_ns()-wall,'cpu_ns':time.process_time_ns()-cpu}
        if not audit['all_references_qualified']:
            raise ValueError('Reference eligibility incomplete; no cohort result claim')
        predictions=json.loads((destination/'predictions.json').read_bytes())
        lookup={row['query']['query_id']:row for row in predictions['rows']}
        metrics={}
        for method in methods:
            rows=[row for row in audit['rows'] if row['method']==method]
            outcomes=Counter(row['outcome'] for row in rows)
            answered=sum(row['prediction_status']=='answered' for row in rows)
            predicted=[lookup[row['query_id']]['methods'][method] for row in rows]
            stats=[row['adapter_accounting'] for row in predicted]
            durations=[row['retrieval']['wall_ns'] for row in predicted]
            metrics[method]={
                'query_count':len(rows),'correct':outcomes['correct'],'wrong':outcomes['wrong'],
                'unknown':outcomes['unknown'],'unverified_answer':outcomes['unverified_answer'],
                'answered':answered,'coverage':answered/len(rows),
                'logical_evidence_bytes_total':sum(x['logical_evidence_bytes'] for x in stats),
                'logical_evidence_bytes_median':statistics.median(x['logical_evidence_bytes'] for x in stats),
                'physical_source_read_bytes':sum(x['physical_source_bytes_read'] for x in stats),
                'index_source_read_bytes':sum(x['setup']['index_source_bytes_read'] for x in stats),
                'setup_wall_ns_included_in_retrieval':sum(x['setup']['wall_ns'] for x in stats),
                'retrieval_wall_ns':sum(durations),
                'retrieval_cpu_ns':sum(x['retrieval']['cpu_ns'] for x in predicted),
                'certificate_source_read_bytes':sum(x['certificate_source_read_bytes'] or 0 for x in predicted),
                'certificate_construction_wall_ns':sum(x['certificate_construction']['wall_ns'] for x in predicted),
                'independent_audit_wall_ns':sum(x['audit']['wall_ns'] for x in rows),
                'projects':{project:dict(Counter(x['outcome'] for x in rows if x['project_id']==project)) for project in projects}}
        paired=[]
        for q in queries:
            rows={row['method']:row for row in audit['rows'] if row['query_id']==q.query_id}
            evidence=lookup[q.query_id]['methods']
            paired.append({'query_id':q.query_id,'project_id':q.project_id,
                'outcomes':{name:row['outcome'] for name,row in rows.items()},
                'selected_minus_traversal_bytes':evidence['selected']['resolution']['bytes_read']-evidence['on_demand_traversal']['resolution']['bytes_read']})
        summaries[mode]={'aggregate':metrics,'paired':paired,
            'all_references_qualified':True,'batch_total_including_audits':total,
            'common_receipt_preparation':audit['receipt_preparation'],
            'common_question_qualification_wall_ns':sum(x['wall_ns'] for x in audit['reference_qualification'].values())}
    result={'status':'paired_development_receipt_audit_complete','registry_sha256':expected_sha,
        'project_count':len(projects),'query_count':len(queries),'modes':summaries,
        'common_qualification':registry.get('common_qualification'),
        'limits':['Previously inspected development only; not fresh confirmation or generalization.',
                  'Single bounded timing pass per mode; OS page cache not controlled; no latency inference.',
                  'Warm source/index setup is charged at project first use; modes never share method caches.',
                  'BM25 evidence bytes alone omit full index source reads; total physical/setup costs are explicit.',
                  'All answered, wrong, unknown and unverified rows retained. Reference audit is evaluation-only; compiler/preparation is not an uncharged operational feature.',
                  'Shared lexical/import-binding primitives; independent traversal walk, not an independent parser.']}
    with (output/'summary.json').open('x') as stream:
        json.dump(result,stream,indent=2)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry',type=Path,required=True)
    parser.add_argument('--registry-sha256',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=run(args.registry,args.registry_sha256,args.output)
    print(json.dumps({'status':result['status'],'projects':result['project_count'],
                      'queries':result['query_count'],
                      'modes':{m:r['aggregate'] for m,r in result['modes'].items()}},indent=2))


if __name__=='__main__':
    main()
