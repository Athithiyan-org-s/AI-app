import io

p = r"D:\project\New folder\ai_app\database.py"
s = io.open(p, encoding="utf-8").read()

old_chat = """class Chat(Base):
    __tablename__ = "chats"
    id = Column(String(64), primary_key=True, default=lambda: uuid.uuid4().hex)
    title = Column(String(255), nullable=False, default="New chat")
    pinned = Column(Boolean, default=False)
    archived = Column(Boolean, default=False)
    project_id = Column(String(64), ForeignKey("projects.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(String(64), default=utc_now)
    updated_at = Column(String(64), default=utc_now)"""
new_chat = """class Chat(Base):
    __tablename__ = "chats"
    id = Column(String(64), primary_key=True, default=lambda: uuid.uuid4().hex)
    title = Column(String(255), nullable=False, default="New chat")
    pinned = Column(Boolean, default=False)
    archived = Column(Boolean, default=False)
    project_id = Column(String(64), ForeignKey("projects.id", ondelete="SET NULL"), nullable=True)
    classification = Column(String(32), default="user", nullable=False)
    created_at = Column(String(64), default=utc_now)
    updated_at = Column(String(64), default=utc_now)"""
assert old_chat in s
s = s.replace(old_chat, new_chat)

old_migration = """            chat_cols = {r[1] for r in conn.execute(text("PRAGMA table_info(chats)")).fetchall()}
            if "archived" not in chat_cols:
                conn.execute(text("ALTER TABLE chats ADD COLUMN archived BOOLEAN DEFAULT 0"))"""
new_migration = """            chat_cols = {r[1] for r in conn.execute(text("PRAGMA table_info(chats)")).fetchall()}
            if "archived" not in chat_cols:
                conn.execute(text("ALTER TABLE chats ADD COLUMN archived BOOLEAN DEFAULT 0"))
            if "classification" not in chat_cols:
                conn.execute(text("ALTER TABLE chats ADD COLUMN classification VARCHAR(32) DEFAULT 'user' NOT NULL"))

            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_chats_classification ON chats(classification)"
            ))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_messages_chat_id_id ON messages(chat_id, id)"
            ))

            # One-time, conservative reclassification of clearly internal benchmark runs.
            marker = conn.execute(
                text("SELECT value_json FROM settings WHERE key = 'migration_benchmark_classification_v1'")
            ).fetchone()
            if marker is None:
                backup_dir = self.db_path.parent / "backups"
                backup_dir.mkdir(parents=True, exist_ok=True)
                try:
                    import shutil
                    backup_path = backup_dir / (self.db_path.stem + ".classification_backup.sqlite3")
                    if not backup_path.exists():
                        shutil.copy2(self.db_path, backup_path)
                except OSError:
                    pass
                conn.execute(text(
                    "UPDATE chats SET classification = 'benchmark' "
                    "WHERE classification = 'user' AND ("
                    "  title LIKE 'bench-%' OR title LIKE 'E300 %' OR title LIKE 'E300-%' "
                    "  OR title LIKE 'Live E2E%' OR title LIKE 'E2E %' OR title LIKE 'TF-%'"
                    ")"
                ))
                conn.execute(text(
                    "INSERT INTO settings(key, value_json, updated_at) VALUES ('migration_benchmark_classification_v1', 'true', :ts)"
                ), {"ts": utc_now()})"""
assert old_migration in s
s = s.replace(old_migration, new_migration)

io.open(p, "w", encoding="utf-8", newline="").write(s)
print("database.py patched")
