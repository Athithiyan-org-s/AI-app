(function () {
  if (/^\/c\/[^/]+\/?$/.test(location.pathname)) {
    document.documentElement.dataset.chatBoot = "loading";
    if ("scrollRestoration" in history) history.scrollRestoration="manual";
  }
  try {
    var saved = localStorage.getItem("ai-app-theme") || "system";
    var theme = (saved === "light" || saved === "dark")
      ? saved
      : (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    document.documentElement.dataset.theme = theme;
  } catch (e) {
    document.documentElement.dataset.theme = "dark";
  }
})();
