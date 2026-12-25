"""Allowlisted tool contracts and a local MCP calculator."""
import asyncio
from decimal import Decimal
from typing import Literal

from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session
from pydantic import BaseModel, ConfigDict, Field


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Search(Args):
    """搜索当前有效的企业制度，必要时分主题多次检索。"""
    query: str = Field(min_length=1, max_length=200)


class Read(Args):
    """按本轮搜索返回的 C 编号阅读同文档的指定分块，从 0 开始。"""
    citation: str = Field(pattern=r"^C[1-9]\d?$")
    index: int = Field(default=0, ge=0, le=10000)


class Profile(Args):
    """取得登录用户的角色和部门。"""


class Calculation(Args):
    """精确计算两个数，percent 表示 a/b*100。"""
    op: Literal["add", "subtract", "multiply", "divide", "percent"]
    a: float = Field(ge=-1e12, le=1e12, allow_inf_nan=False)
    b: float = Field(ge=-1e12, le=1e12, allow_inf_nan=False)


class Report(Args):
    """仅在用户明确要求报告时调用，返回待用户确认的最终草稿。"""
    text: str = Field(min_length=1, max_length=3000)


REGISTRY = dict(search_knowledge=Search, read_document=Read, get_user_info=Profile,
                calculator=Calculation, create_report=Report)
TOOLS = [dict(type="function", function=dict(name=k, description=v.__doc__,
         parameters=v.model_json_schema())) for k, v in REGISTRY.items()]
mcp = FastMCP("enterprise-arithmetic")


@mcp.tool()
def calculator(op: str, a: float, b: float) -> str:
    """Calculate two bounded numbers without executing expressions."""
    args = Calculation(op=op, a=a, b=b)
    x, y = Decimal(str(args.a)), Decimal(str(args.b))
    result = {"add": lambda: x+y, "subtract": lambda: x-y,
              "multiply": lambda: x*y, "divide": lambda: x/y,
              "percent": lambda: x*100/y}[op]()
    return format(result.quantize(Decimal("0.000001")).normalize(), "f")


async def calculate(args):
    async with asyncio.timeout(5):
        async with create_connected_server_and_client_session(mcp) as session:
            reply = await session.call_tool("calculator", args.model_dump())
            if not reply.isError:
                return reply.content[0].text
    raise ValueError("invalid calculation")
