from functools import lru_cache
from typing import Annotated

import strawberry
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from strawberry.fastapi import GraphQLRouter
from strawberry.scalars import JSON
from strawberry.types import Info
from starlette.concurrency import run_in_threadpool

from core import Research, scope


@lru_cache
def service():
    return Research()


def tenant_header(x_tenant_id: Annotated[str, Header()]):
    try:
        scope(x_tenant_id)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    return x_tenant_id


async def context(x_tenant_id: Annotated[str, Header()]):
    return {"tenant": tenant_header(x_tenant_id)}


@strawberry.type
class Query:
    @strawberry.field
    async def documents(self, info: Info) -> JSON:
        return await run_in_threadpool(service().documents, info.context["tenant"])

    @strawberry.field
    async def search(self, info: Info, question: str) -> JSON:
        return await run_in_threadpool(service().search, info.context["tenant"], question)

    @strawberry.field
    async def answer(self, info: Info, question: str) -> JSON:
        if not 1 <= len(question) <= 2000:
            raise ValueError("Question must be 1–2000 characters")
        return await run_in_threadpool(service().answer, info.context["tenant"], question)

    @strawberry.field
    async def summarize(self, info: Info, document: str) -> JSON:
        return await run_in_threadpool(service().summarize, info.context["tenant"], document)


app = FastAPI()
app.include_router(GraphQLRouter(strawberry.Schema(query=Query), context_getter=context), prefix="/graphql")


@app.post("/upload")
async def upload(x_tenant_id: Annotated[str, Header()], files: Annotated[list[UploadFile], File()]):
    tenant = tenant_header(x_tenant_id)
    if len(files) > 10:
        raise HTTPException(400, "Upload at most 10 files per request")
    results = []
    for file in files:
        try:
            content = await file.read(20 * 1024 * 1024 + 1)
            document = await run_in_threadpool(service().ingest, tenant, file.filename or "", content)
            results.append({"name": file.filename, "document": document})
        except Exception as error:
            results.append({"name": file.filename, "error": str(error)})
        finally:
            await file.close()
    return results
