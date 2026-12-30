// Companion Figma Plugin for authorized canvas edits unavailable via REST API.
figma.on("run", () => {
  const selection = figma.currentPage.selection;
  figma.notify(`ThinkFrame AI Companion ready (${selection.length} node(s) selected).`);
  figma.closePlugin();
});
