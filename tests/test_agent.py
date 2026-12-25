import json
from uuid import UUID

import httpx
import pytest
from fastapi import HTTPException

from app.main import app
from app.llm import DeepSeekProvider


class Runs:
    def __init__(self):
        self.data = {}

    def save(self, run, owner):
        self.data[owner, run["id"]] = run

    def get(self, uid, owner):
        if (owner, str(uid)) not in self.data:
            raise HTTPException(404)
        return self.data[owner, str(uid)]

    def decide(self, uid, owner, status):
        run = self.get(uid, owner)
        if run["status"] != "pending":
            raise HTTPException(409)
        run["status"] = status
        return run


@pytest.fixture
def script(client):
    turns, history = [], []

    def reply(request):
        history.append(json.loads(request.content))
        result = turns.pop(0)
        if isinstance(result, int):
            return httpx.Response(result)
        if isinstance(result, tuple):
            name, args = result
            msg = {"tool_calls":[{"id":str(len(history)), "type":"function",
                   "function":{"name":name, "arguments":json.dumps(args)}}]}
        else:
            msg = {"content":result}
        return httpx.Response(200, json={"choices":[{"message":msg}]})

    original = app.state.agent_runs
    app.state.agent_runs = Runs()
    app.state.llm_provider = DeepSeekProvider("test-secret", transport=httpx.MockTransport(reply))
    try:
        yield turns, history
    finally:
        app.state.agent_runs = original


def travel(client):
    response = client.post("/documents", files={"file":("travel.txt",
        "员工差旅管理制度\n\n一线城市住宿费用上限为每晚600元。".encode(),"text/plain")})
    assert response.status_code == 202
    return UUID(response.json()["id"])


url = "/agent/runs"
search = ("search_knowledge", {"query":"住宿费用"})
calc = ("calculator", {"op":"multiply", "a":600, "b":3})


@pytest.mark.parametrize("approve", [True, False])
def test_report(client, script, approve):
    uid = travel(client)
    turns, history = script
    turns.extend([search, ("read_document", {"citation":"C1"}), calc,
                  ("create_report", {"text":"三晚共1800元 [C1]"})])
    run = client.post(url,json={"query":"计算住宿费用，生成报告"}).json()
    assert run["status"] == "pending", run
    assert len(history[0]["tools"]) == 5
    assert "1800" in history[-1]["messages"][-1]["content"]
    assert run["steps"][1]["summary"] == "完成"
    assert "scope" not in run and "sources" not in run
    path = url+"/"+run["id"]
    assert client.post(url,json={"query":"继续","parent":run["id"]}).status_code == 409
    action = path+"/decision"
    result = client.post(action,json={"approve":approve}).json()
    assert result["status"] == ("approved" if approve else "rejected")
    assert client.post(action,json={"approve":True}).status_code == 409
    app.state.document_store.delete(uid)
    assert client.get(path).status_code == 403


def test_memory_and_owner(client, script):
    turns, history = script
    turns.extend([503, calc, "1800", ("get_user_info",{}), "管理员"])
    run = client.post(url,json={"query":"600*3"}).json()
    parent = {"parent":run["id"], "query":"我是谁"}
    assert client.post(url,json=parent).json()["status"] == "completed"
    assert history[3]["messages"][2]["content"] == "1800"
    client.post("/auth/logout")
    path = url+"/"+run["id"]
    assert client.get(path).status_code == 401
    client.post("/auth/login",json={"username":"user","password":"user-test-password"})
    assert client.get(path).status_code == 404
    assert client.post(url,json=parent).status_code == 404
    assert client.post(path+"/decision",json={"approve":True}).status_code == 404


def test_recovery(client,script):
    turns, history = script
    turns.extend([("shell",{}),("get_user_info",{"role":"admin"}),calc,"1800"])
    run = client.post(url,json={"query":"600*3"}).json()
    assert run["status"] == "completed"
    assert [s["summary"] for s in run["steps"][:2]] == ["调用失败"]*2


def test_confidential_content_never_reaches_model(client, script):
    r = client.post("/documents",
        files={"file": ("private.txt", "住宿费用 机密标记ZX987".encode(), "text/plain")},
        data={"department":"finance","classification":"confidential",
              "allowed_departments":"finance,executive"})
    assert r.status_code == 202
    client.post("/auth/logout")
    client.post("/auth/login",json={"username":"user","password":"user-test-password"})
    turns, history = script
    turns.extend([search, ("read_document", {"citation":"C1"}), "没有依据"])
    run = client.post(url,json={"query":"住宿费用"}).json()
    assert run["status"] == "insufficient"
    assert run["contexts"] == []
    assert "ZX987" not in str(history)


def test_citation_repair(client, script):
    travel(client)
    script[0].extend([search, "600元 [C8]", "600元 [C1]"])
    run = client.post(url,json={"query":"住宿费用"}).json()
    assert run["answer"] == "600元 [C1]"


@pytest.mark.parametrize("sequence,expected", [
    ([search,"随意猜测"],"insufficient"),
    (["随意猜测"],"insufficient"),
    ([calc,"[C99]","[C100]"],"failed"),
    ([("get_user_info",{})]*9,"failed"),
    ([503,503],"failed"),
])
def test_limits(client,script,sequence,expected):
    script[0].extend(sequence)
    run = client.post(url,json={"query":"测试"}).json()
    assert run["status"] == expected
    assert len(run["steps"]) <= 8
