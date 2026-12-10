(() => {
  try {
    const storedTheme = localStorage.getItem("theme");
    const theme = storedTheme || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    document.documentElement.dataset.theme = theme;

    const storedLang = localStorage.getItem("lang");
    const lang = storedLang === "en" ? "en" : "zh";
    document.documentElement.dataset.lang = lang;
    document.documentElement.lang = lang === "en" ? "en" : "zh-CN";
  } catch (error) {
    document.documentElement.dataset.theme = "light";
    document.documentElement.dataset.lang = "zh";
  }
})();
