import tempfile
import unittest
from pathlib import Path
from ai_app.store import Store


class RevisionTests(unittest.TestCase):
    def test_edit_keeps_context_and_original(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory) / "chats.sqlite")
            original = store.create()
            for role, content in [("user", "First"), ("assistant", "Reply"), ("user", "Revise")]:
                store.add(original, role, content)
            before = store.get(original)["messages"]
            revised = store.fork(original, before[-1]["id"])
            self.assertEqual([turn["content"] for turn in store.get(revised)["messages"]], ["First", "Reply"])
            self.assertEqual(store.get(original)["messages"], before)
            self.assertIsNone(store.fork(original, before[1]["id"]))
