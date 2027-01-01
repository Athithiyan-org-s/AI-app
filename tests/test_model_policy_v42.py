"""Offline regression fixtures. No downloads, process launch, database or GPU required."""
from types import SimpleNamespace
from decimal import Decimal
import json

import pytest

from ai_app import model_policy as policy
from ai_app.calculations import sales_answer
from ai_app.logic_engine import solve_ordering_puzzle
from ai_app.output_contract import invoice_answer
from ai_app.router import classify_request


def configuration(root):
    return SimpleNamespace(hf_root=root, default_instruct_file="instruct.gguf",
                           default_reasoning_file="reasoning.gguf")


def resources(ram,gpu):
    return SimpleNamespace(ram_available_bytes=ram*policy.MIB,gpu_vram_total_mb=4096,
                           gpu_vram_free_mb=gpu,physical_cores=8,disk_free_bytes=10**10)


def test_inventory_and_vision(tmp_path):
    specs=policy.manifest(configuration(tmp_path))
    assert len(specs)==5
    assert all(len(specs[k].sha)==64 for k in (policy.GENERAL,policy.DEEP,policy.CODER))
    assert not any(policy.discovered(configuration(tmp_path),s) for s in specs.values())


def test_no_phantom_vram(tmp_path):
    models=policy.manifest(configuration(tmp_path))
    cpu=policy.admission(models[policy.GENERAL],resources(10000,0),14000)
    assert cpu["n_gpu_layers"]==0 and not cpu["flash_attn"]
    with pytest.raises(MemoryError):
        policy.admission(models[policy.CODER],resources(7300,3800),12000)
    with pytest.raises(MemoryError):
        policy.admission(models[policy.CODER],resources(14500,3800),3000)
    hybrid=policy.admission(models[policy.CODER],resources(15000,3600),18000)
    assert 0<hybrid["n_gpu_layers"]<48 and hybrid["ctx_size"]<=4096
    assert hybrid["batch_size"]<=64


def test_effort_and_coding_routes():
    hello=classify_request("hello")
    assert policy.choose(hello,"hello","auto")[0]==policy.INSTANT
    for level,role in [("instant",policy.INSTANT),("medium",policy.REASON),
                       ("high",policy.REASON),("extra_high",policy.REASON)]:
        assert policy.choose(hello,"hello",level)[0]==role
    prompt="Design a software architecture for this service with a worker queue."
    assert policy.choose(classify_request(prompt),prompt,"auto")[0]==policy.REASON


class Worker:
    base_url=""
    telemetry=SimpleNamespace(context_length=4096,model_path="")
    _proc=None
    stopped=False
    def __init__(self,partial=False):
        self.calls=[]
        self.partial=partial
    def cancelled(self,request_id):
        return self.stopped
    def ensure_resident(self,path,*args,**kwargs):
        self.calls.append(path)
    def stream_chat(self,*args,**kwargs):
        if len(self.calls)==1:
            if self.partial:
                yield {"type":"delta","text":"partial"}
            yield {"type":"error","code":"stream_interrupted"}
        else:
            yield {"type":"delta","text":"second"}
            yield {"type":"stats","stats":{"finish_reason":"stop"}}


@pytest.mark.parametrize("partial",[False,True])
def test_never_join_attempts(tmp_path,monkeypatch,partial):
    monkeypatch.setattr(policy,"diagnostics",lambda cfg:None)
    monkeypatch.setattr(policy,"health",{})
    monkeypatch.setattr(policy,"failures",policy.deque())
    monkeypatch.setattr(policy,"verified",{})
    monkeypatch.setattr("ai_app.context_manager.count_tokens",lambda *args:20)
    worker=Worker(partial)
    manager=SimpleNamespace(config=configuration(tmp_path),
                            language_models=lambda:{k:k for k in policy.FALLBACKS})
    run=policy.Execution(manager,worker,None,"r",policy.INSTANT,"structured",1024)
    run.acquire()
    events=list(run.stream([{"role":"user","content":"request"}],max_tokens=100))
    assert [e["text"] for e in events if e["type"]=="delta"]==(["partial"] if partial else ["second"])
    assert len(worker.calls)==(1 if partial else 2)
    worker.stopped=True
    assert list(run.stream([],max_tokens=100))==[{"type":"cancelled"}]


def test_sale_revisions_and_labeled_invoice():
    sale="""240 products purchased at ₹375 each.
50% sold at 25% profit.
30% sold at 10% loss.
15% sold at 40% profit.
Remaining products damaged.
Transportation: ₹3500
Packaging: ₹1200"""
    answer=sales_answer(sale,"Updated transportation: ₹5000. Updated packaging: ₹2000.")
    assert "Damaged | 12" in answer
    assert "₹99,450" in answer and "₹4,750 | ₹2,450" in answer
    assert "5.02% | 2.53%" in answer
    result=json.loads(invoice_answer("""A: ₹80 quantity 2.
B: ₹120 quantity 3.
Remove A. Increase B quantity to 5. Apply 10% discount. Calculate individual totals."""))
    assert Decimal(str(result["grand_total"]))==540


def test_inferred_entities_without_roster():
    puzzle="B immediately follows A. C is before A. D immediately follows B. E is before C."
    assert solve_ordering_puzzle(puzzle)["solutions"]==["E -> C -> A -> B -> D"]


def test_cancelled_load_never_selects_another_model(tmp_path,monkeypatch):
    monkeypatch.setattr(policy,"diagnostics",lambda cfg:None)
    manager=SimpleNamespace(config=configuration(tmp_path),language_models=lambda:{policy.INSTANT:"model"})
    engine=Worker()
    engine.stopped=True
    with pytest.raises(InterruptedError):
        policy.Execution(manager,engine,None,"r",policy.INSTANT,"structured",1024).acquire()
    assert not engine.calls


def test_integrity_cache_and_changed_file(tmp_path,monkeypatch):
    import hashlib
    cfg=configuration(tmp_path)
    content=b"local-fixture"
    spec=policy.Model("fixture","model.gguf",len(content),2,4096,
                      hashlib.sha256(content).hexdigest(),"fixture")
    path=spec.path(cfg)
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    monkeypatch.setattr(policy,"verified",{})
    monkeypatch.setattr(policy,"invalid",{})
    monkeypatch.setattr(policy,"inspect_gguf",lambda p:dict(metadata_available=True,
        chat_template_present=True,**{"general.architecture":"fixture"}))
    policy.verify(cfg,spec,lambda:False)
    policy.verify(cfg,spec,lambda:True)  # unchanged content skips the expensive scan
    path.unlink()
    path.write_bytes(b"x"*len(content))
    import os
    os.utime(path,(100,100))
    with pytest.raises(ValueError):
        policy.verify(cfg,spec,lambda:False)
    assert not policy.discovered(cfg,spec)

def test_hidden_section_recovery(tmp_path, monkeypatch):
    monkeypatch.setattr(policy, "diagnostics", lambda cfg: None)
    monkeypatch.setattr(policy, "health", {})
    monkeypatch.setattr(policy, "failures", policy.deque())
    monkeypatch.setattr("ai_app.context_manager.count_tokens", lambda *args: 20)
    worker = Worker(True)
    manager = SimpleNamespace(config=configuration(tmp_path),
                              language_models=lambda: {k:k for k in policy.FALLBACKS})
    run = policy.Execution(manager, worker, None, "r", policy.INSTANT, "structured", 1024)
    run.acquire()
    section = ""
    for event in run.stream([], section_buffered=True, max_tokens=100):
        if event.get("phase") == "preparing":
            section = ""
        if event["type"] == "delta":
            section += event["text"]
    assert section == "second"


def test_local_calendar_and_batch():
    from ai_app.calculations import date_answer, expression_answer
    assert date_answer("Days between 29 Feb 2024 and 1 March 2024") == "1 calendar day"
    assert "Total = 42" in expression_answer("10% of 200; 11 × 2")


def test_inline_invoice():
    raw = '{"items":[{"name":"Pen","quantity":2,"price":5}]}'
    result = invoice_answer("Input: "+raw+" Double Pen quantity. Apply a discount of 10% to all items. Return JSON with grand total.")
    assert json.loads(result)["grand_total"] == 18

def test_small_gpu_profile_preserves_reserve(tmp_path):
    spec = policy.manifest(configuration(tmp_path))[policy.INSTANT]
    selected = policy.admission(spec, resources(3100, 3050), 9000)
    assert selected["ctx_size"] == 2048 and selected["batch_size"] == 64
    tight = policy.admission(spec, resources(2600, 2650), 3200)
    assert tight["ctx_size"] == 2048 and tight["n_gpu_layers"] >= 17
    with pytest.raises(MemoryError):
        policy.admission(spec, resources(3100, 0), 9000)
    with pytest.raises(MemoryError):
        policy.admission(spec, resources(2600, 0), 3200)


def test_only_ministral_can_be_admitted(monkeypatch):
    assert set(policy.FALLBACKS) == {policy.INSTANT, policy.REASON}
    assert all(set(v) <= set(policy.ACTIVE_FILES) for v in policy.FALLBACKS.values())
    monkeypatch.setenv("THINKFRAME_ROUTE_GREETING", policy.CODER)
    assert policy.choose(classify_request("hello"), "hello", "auto")[0] == policy.INSTANT


def test_projector_cpu_placement_is_bounded(tmp_path):
    model=policy.manifest(configuration(tmp_path))[policy.INSTANT]
    settings=policy.admission(model,resources(4350,2660),6200,2048,1060)
    assert settings["cpu_projector"] and settings["ctx_size"]==2048
    for ram,commit in [(3000,6000),(4400,2000),(4500,None)]:
        with pytest.raises(MemoryError):
            policy.admission(model,resources(ram,2660),commit,2048,1060)
