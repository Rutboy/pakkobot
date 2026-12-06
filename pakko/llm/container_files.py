import re
from pathlib import PurePosixPath
from typing import Any

from openai import AsyncOpenAI

from pakko.files import MAX_ARTIFACT_BYTES, SAFE_SUFFIXES, Artifact, validated_artifact

FILE_ID = re.compile(r"cfile_[a-zA-Z0-9]{1,128}")
CONTAINER_ID = re.compile(r"cntr_[a-zA-Z0-9]{1,128}")


def completed_code(items: list[Any], container: str) -> bool:
    return any(
        getattr(item, "type", None) == "code_interpreter_call"
        and getattr(item, "status", None) == "completed"
        and getattr(item, "container_id", None) == container
        for item in items
    )


def confirmed_container_files(
    items: list[Any], container: str, uploaded_ids: set[str]
) -> tuple[tuple[str, str], ...]:
    if not completed_code(items, container):
        return ()
    files: dict[str, str] = {}
    for item in items:
        if getattr(item, "type", None) != "message":
            continue
        for part in item.content:
            for citation in getattr(part, "annotations", None) or ():
                if (
                    getattr(citation, "type", None) == "container_file_citation"
                    and citation.container_id == container
                    and FILE_ID.fullmatch(citation.file_id)
                    and citation.file_id not in uploaded_ids
                    and PurePosixPath(citation.filename).suffix.casefold() in SAFE_SUFFIXES
                ):
                    files.setdefault(citation.file_id, citation.filename)
    return tuple(files.items())[:3]


async def extract_artifact(
    client: AsyncOpenAI,
    container: str,
    file_id: str,
    filename: str,
    limit: int,
) -> Artifact:
    if not CONTAINER_ID.fullmatch(container) or not FILE_ID.fullmatch(file_id):
        raise ValueError("Invalid container file identity")
    metadata = await client.containers.files.retrieve(file_id, container_id=container)
    declared_size: int | None = metadata.bytes
    limit = min(limit, MAX_ARTIFACT_BYTES)
    if (
        metadata.id != file_id
        or metadata.container_id != container
        or metadata.source != "assistant"
        or PurePosixPath(metadata.path).name != PurePosixPath(filename).name
        or (declared_size is not None and not 0 < declared_size <= limit)
    ):
        raise ValueError("Unverified container artifact")
    buffer = bytearray()
    async with client.containers.files.content.with_streaming_response.retrieve(
        file_id,
        container_id=container,
    ) as stream:
        async for part in stream.iter_bytes(chunk_size=65_536):
            if len(buffer) + len(part) > (declared_size if declared_size is not None else limit):
                raise ValueError("Container artifact size exceeds its metadata")
            buffer.extend(part)
    if declared_size is not None and len(buffer) != declared_size:
        raise ValueError("Incomplete container artifact")
    artifact = validated_artifact(filename, bytes(buffer))
    if len(artifact.data) > limit:
        raise ValueError("Normalized artifact exceeds the download budget")
    return artifact
