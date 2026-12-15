const STRINGS = {
  zh: {
    "reliability.high": "可靠性高",
    "reliability.medium": "可靠性中",
    "reliability.low": "可靠性低",
    "years": "岁",
    "delta.older": "偏高",
    "delta.younger": "偏低",
    "delta.consistent": "与同龄人相当",
    "delta.olderText": "实际年龄低于 80% 参考区间下界，预测免疫年龄偏高。",
    "delta.youngerText": "实际年龄高于 80% 参考区间上界，预测免疫年龄偏低。",
    "delta.consistentText": "实际年龄落在 80% 参考区间内，预测与同龄人相当。",
    "narrative.prefix": "本次估计主要受以下指标影响：",
    "narrative.item": "{label}（{value} 年）",
    "narrative.none": "各指标贡献较小，估计接近模型基线。",
    "warning.more": "另有 {count} 项提示。",
    "error.summary": "请修正以下 {count} 项输入：",
    "error.required": "必填。",
    "error.number": "请输入有效数字。",
    "error.range": "应在 {min}–{max} 之间。",
    "error.positive": "必须大于 0。",
    "error.ageRange": "实际年龄应在 18–100 岁之间。",
    "error.network": "网络请求失败，请检查连接后重试。",
    "error.timeout": "请求超时，请稍后重试。",
    "error.server": "预测失败，请稍后重试。",
    "error.invalid": "输入不合法，请检查后重试。",
    "chart.baseline": "基线",
    "chart.estimate": "估计",
    "chart.lower": "拉低",
    "chart.higher": "推高",
    "chart.baselineValue": "基线 {value} 岁",
    "chart.estimateValue": "估计 {value} 岁",
    "chart.gaugeLabel": "估计免疫年龄 {age} 岁；80% 区间 {lower} 至 {upper} 岁。",
    "cohort.low": "偏低",
    "cohort.high": "偏高",
    "cohort.typical": "常见",
  },
  en: {
    "reliability.high": "High reliability",
    "reliability.medium": "Medium reliability",
    "reliability.low": "Low reliability",
    "years": "years",
    "delta.older": "Older",
    "delta.younger": "Younger",
    "delta.consistent": "Consistent",
    "delta.olderText": "Chronological age is below the 80% interval; the estimated immune age is older.",
    "delta.youngerText": "Chronological age is above the 80% interval; the estimated immune age is younger.",
    "delta.consistentText": "Chronological age falls inside the 80% interval; the estimate is consistent with peers.",
    "narrative.prefix": "This estimate is mainly influenced by:",
    "narrative.item": "{label} ({value} y)",
    "narrative.none": "No single marker dominates; the estimate is close to the model baseline.",
    "warning.more": "{count} more flag(s).",
    "error.summary": "Please fix the following {count} input(s):",
    "error.required": "Required.",
    "error.number": "Enter a valid number.",
    "error.range": "Must be between {min} and {max}.",
    "error.positive": "Must be greater than 0.",
    "error.ageRange": "Chronological age must be between 18 and 100.",
    "error.network": "Network request failed. Check your connection and try again.",
    "error.timeout": "The request timed out. Please try again.",
    "error.server": "Prediction failed. Please try again later.",
    "error.invalid": "Invalid input. Please review the fields.",
    "chart.baseline": "Baseline",
    "chart.estimate": "Estimate",
    "chart.lower": "lower",
    "chart.higher": "higher",
    "chart.baselineValue": "Baseline {value} y",
    "chart.estimateValue": "Estimate {value} y",
    "chart.gaugeLabel": "Estimated immune age {age} years; 80% interval {lower} to {upper} years.",
    "cohort.low": "low",
    "cohort.high": "high",
    "cohort.typical": "typical",
  },
};

export function getLang() {
  return document.documentElement.dataset.lang === "en" ? "en" : "zh";
}

export function setLang(lang) {
  const next = lang === "en" ? "en" : "zh";
  document.documentElement.dataset.lang = next;
  document.documentElement.lang = next === "en" ? "en" : "zh-CN";
  try {
    localStorage.setItem("lang", next);
  } catch (error) {
    /* storage may be unavailable */
  }
  return next;
}

export function t(key, variables = {}) {
  const lang = getLang();
  let value = (STRINGS[lang] && STRINGS[lang][key]) || (STRINGS.zh && STRINGS.zh[key]) || key;
  for (const [name, replacement] of Object.entries(variables)) {
    value = value.replaceAll(`{${name}}`, String(replacement));
  }
  return value;
}
