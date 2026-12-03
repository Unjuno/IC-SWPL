"""Unit tests for diagnostics and split auditing; no model/data downloads."""
from src.data import make_row, near_duplicate_pairs
from src.run import partial_flops, read_config
from pathlib import Path


def test_near_duplicates():
    a=make_row("gsm8k","train",0,{"question":"one two three four five six seven eight","answer":"#### 1"})
    b=make_row("gsm8k","train",1,{"question":"ONE two three four five six seven eight","answer":"#### 2"})
    c=make_row("gsm8k","train",2,{"question":"other words entirely","answer":"#### 3"})
    assert near_duplicate_pairs([a],[b,c])==[{"left_id":a["id"],"right_id":b["id"],"jaccard":1.0}]


def test_partial_flops():
    c=read_config(Path(__file__).resolve().parents[1]/"configs/f3.json")
    f=partial_flops(c,"frozen",8,3)
    assert f["target_linear_flops_est"]==2*1024*3072*10
    assert f["controller_dense_flops_est"]==0
    assert partial_flops(c,"swpl_corr",8,3)["controller_dense_flops_est"]>0
