"""Resolve an immutable target-only projection for one Tabby model load."""

import asyncio
from hashlib import sha256
from pathlib import Path


class ProjectionResolver:
    def __init__(self):
        self.lock = asyncio.Lock()
        self.info = None
        self.active = None

    async def resolve(self, directory, model, draft, request):
        if request is None:
            return None
        if not directory:
            raise ValueError("Projection requires a configured projection directory")
        async with self.lock:
            return await asyncio.to_thread(self._bind, Path(directory), model, draft, request)

    def _bind(self, directory, model, draft, request):
        from exllamav3.projection import (
            RequestProjection,
            identity,
            load_serving_map,
            map_key,
            prepare_hooks,
        )

        if self.info is None:
            self.info = identity(model.config)
        path = directory / map_key(self.info) / "projection.safetensors"
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != request.digest:
            raise ValueError("Projection map missing or changed. Refresh the model preset.")
        if (
            self.active is not None
            and self.active.digest == request.digest
            and self.active.strength == request.strength
        ):
            return self.active
        directions = load_serving_map(path, self.info)
        if sha256(path.read_bytes()).hexdigest() != request.digest:
            raise ValueError("Projection map changed while loading")
        hooks = prepare_hooks(model, directions, request.strength, mtp=draft)
        self.active = RequestProjection(model, hooks, request.digest, request.strength)
        return self.active
