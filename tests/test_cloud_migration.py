import io
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from ai_app.cloud_worker import extract
from ai_app.store import Store
from scripts.migrate_sqlite import export


class MigrationTests(unittest.TestCase):
    def test_offline_backup_and_repeatable_import(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            store=Store(root/"original.sqlite")
            chat=store.create()
            store.add(chat,"user","தமிழ் - private")
            store.add(chat,"assistant","reply")
            owner=uuid.uuid4()
            self.assertEqual(export(store.path,root/"a",owner,[chat]),(1,2))
            export(store.path,root/"b",owner,[chat])
            self.assertEqual((root/"a/import.sql").read_bytes(),(root/"b/import.sql").read_bytes())
            self.assertEqual(Store(root/"a/source.backup").get(chat),store.get(chat))
            self.assertTrue((root/"a/rollback.sql").is_file())

    def test_document_formats(self):
        from docx import Document
        doc=Document()
        doc.add_paragraph("தமிழ் · Hello")
        buffer=io.BytesIO()
        doc.save(buffer)
        self.assertEqual(extract("note.docx",buffer.getvalue()),"தமிழ் · Hello")
        for suffix,body in [('md','# Learn'),('py','print(1)'),('txt','தமிழ்'),('csv','n,v\n1,2'),('json','{"a":1}')]:
            self.assertEqual(extract("note."+suffix,body.encode()),body)
        with self.assertRaises(ValueError): extract("x.pdf",b"not pdf")
        with self.assertRaises(ValueError): extract("x.txt",b"binary\x00")
