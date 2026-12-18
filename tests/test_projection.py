import unittest
from types import SimpleNamespace

from pydantic import ValidationError

from endpoints.OAI.types.common import CommonCompletionRequest


class ProjectionRequests(unittest.IsolatedAsyncioTestCase):
    def test_disabled_by_default_and_strict_input(self):
        self.assertIsNone(CommonCompletionRequest().projection)
        for bad in (True, {}, {"strength": 0.05, "path": "x"}, {"strength": 2, "digest": "a" * 64},
                    {"strength": 0.1, "digest": "../x"}, {"strength": True, "digest": "b" * 64}):
            with self.assertRaises(ValidationError):
                CommonCompletionRequest(projection=bad)
        request = CommonCompletionRequest(projection={"strength": 0.05, "digest": "a" * 64})
        self.assertEqual(request.model_copy(deep=True).projection.strength, 0.05)

    async def test_stock_needs_no_directory_and_missing_config_fails_closed(self):
        from backends.exllamav3.projection import ProjectionResolver

        resolver = ProjectionResolver()
        self.assertIsNone(await resolver.resolve(None, None, None, None))
        with self.assertRaisesRegex(ValueError, "directory"):
            await resolver.resolve(None, None, None, SimpleNamespace(strength=0.05, digest="a" * 64))
