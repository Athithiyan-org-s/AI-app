import io

p = r"D:\project\New folder\web\styles.css"
s = io.open(p, encoding="utf-8").read()

# 1) Composer area must be the positioning context for the scroll button
s = s.replace("bottom: calc(100% + 12px);", "bottom: calc(100% + 12px);")

# Ensure .tf-composer-area sets position relative (already added) — verify
assert ".tf-composer-area {" in s

# 2) Add conv-title and brand separator styles near .brand-title
old_brand = ".brand-title {"
new_brand = """.brand-separator {
  color: var(--muted);
  font-size: 18px;
  line-height: 1;
  user-select: none;
  margin: 0 4px;
}

.conv-title {
  font-size: 15px;
  font-weight: 600;
  color: var(--text);
  max-width: min(48vw, 480px);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.conv-title[hidden] {
  display: none;
}

.brand-title {"""
assert old_brand in s
s = s.replace(old_brand, new_brand, 1)

# 3) Markdown typography: moderate heading weight, tighter spacing
s = s.replace("font-weight: 600;\n  line-height: 1.3;\n  letter-spacing: -0.015em;", "font-weight: 600;\n  line-height: 1.35;\n  letter-spacing: -0.01em;")
s = s.replace("  margin: 0 0 12px;\n}\n\n.message-text h1,", "  margin: 0 0 14px;\n}\n\n.message-text h1,")
# Reduce list indentation slightly for readability
s = s.replace("padding-left: 24px;\n}\n\n.message-text li + li {", "padding-left: 22px;\n}\n\n.message-text li + li {")

# 4) Shared content-width variable already defined; ensure .messages/.welcome use it (already done)
print("done")
io.open(p, "w", encoding="utf-8", newline="").write(s)
