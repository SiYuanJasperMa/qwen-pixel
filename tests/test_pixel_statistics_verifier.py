import importlib.util
import itertools
from pathlib import Path
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'benchmarks/five_suite_20261128'))
from pixel_paired_statistics import mcnemar_exact,cluster_sign_exact,paired,holm
from verify_pixel_checkpoint_eval import strict,supplement_code_failure,checkpoint_score_folder


def test_exact_mcnemar_matches_known_discordant_cases():
    assert mcnemar_exact(0,0)==1
    assert mcnemar_exact(3,0)==.25
    assert mcnemar_exact(17,2)==pytest.approx(.000728607177734375)


def test_cluster_sign_test_matches_independent_enumeration():
    differences=[2,-1,3,0]
    values=[abs(x) for x in differences if x]
    draws=[sum(a*b for a,b in zip(signs,values)) for signs in itertools.product((-1,1),repeat=len(values))]
    expected=sum(abs(x)>=abs(sum(differences)) for x in draws)/len(draws)
    assert cluster_sign_exact(differences)==expected


def test_pairing_uses_image_hashes_not_unique_task_groups():
    tasks=[{'id':str(i),'source_sha256':str(i//2),'source_group':str(i)} for i in range(6)]
    model={str(i):i<4 for i in range(6)};reference={str(i):i<2 for i in range(6)}
    result=paired(tasks,model,reference,repetitions=100,seed=2)
    assert result['source_image_clusters']==3 and result['unique_cases']==6
    assert result['model_only_success']==2 and result['reference_only_success']==0
    reference.pop('0')
    with pytest.raises(ValueError):paired(tasks,model,reference,repetitions=100)


def test_pending_pair_outcome_is_not_counted_as_failure():
    tasks=[{'id':'a','source_sha256':'x'}]
    with pytest.raises(ValueError):paired(tasks,{'a':True},{'a':None},repetitions=1)


def test_holm_adjustment_is_monotone_and_bounded():
    values=holm({'a':.01,'b':.04,'c':.2})
    assert values=={'a':.03,'b':.08,'c':.2}


def test_strict_frozen_threshold_preserves_raw_pass():
    raw={'judge':{'instruction_adherence':5,'preservation':5,'visual_quality':3,
                 'target_extent_score':5,'target_extent_complete':True,'pass':True}}
    assert strict(raw) is False and raw['judge']['pass'] is True
    raw['judge']['visual_quality']=4
    assert strict(raw) is True


def test_complete_saved_key_error_is_known_program_failure(tmp_path):
    (tmp_path/'program.py').write_text("def edit(image): return glyphs['g']\n")
    (tmp_path/'visible_answer.txt').write_text('completed program answer')
    generation={'execution':{'status':'failed','error':'Traceback (most recent call last):\n  File "run.py", line1, in edit\nKeyError: \'g\''},
                'call_metadata':{'finish_reason':'stop','truncated':False,'output_tokens':100}}
    value=supplement_code_failure({'status':'execution_pending'},generation,tmp_path)
    assert value['status']=='method_failure' and value['image_pass'] is False
    (tmp_path/'program.py').unlink()
    assert supplement_code_failure({'status':'execution_pending'},generation,tmp_path)['status']=='execution_pending'


def test_unknown_or_truncated_trace_is_not_a_confirmed_key_error(tmp_path):
    (tmp_path/'program.py').write_text('program')
    (tmp_path/'visible_answer.txt').write_text('answer')
    generation={'execution':{'status':'failed','error':'Connection broken; KeyError somewhere'},
                'call_metadata':{'finish_reason':'stop','truncated':False,'output_tokens':100}}
    assert supplement_code_failure({'status':'execution_pending'},generation,tmp_path)['status']=='execution_pending'


def test_new_scoring_directory_keeps_legacy_references_available(tmp_path):
    import json
    new=tmp_path/'runs/new_scores';(new/'editval/current').mkdir(parents=True)
    (tmp_path/'runs/current_full_sft27_training.json').write_text(json.dumps({'scorer_output':str(new)}))
    assert checkpoint_score_folder(tmp_path,'current')==new/'editval/current'
    assert checkpoint_score_folder(tmp_path,'legacy')==tmp_path/'runs/paper_checkpoint_scores_v3/editval/legacy'
