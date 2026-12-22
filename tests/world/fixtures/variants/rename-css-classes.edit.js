/* ecosim-edit
{"name": "rename-css-classes", "description": "Neutral: presentation classes renamed in the DOM and the stylesheets; nothing visible changes.", "kind": "neutral", "expected": "none", "pages": ["*"]}
*/
var map = {price: "cost", block: "panel", container: "wrap", field: "row"};
var rx = new RegExp("\\.(" + Object.keys(map).join("|") + ")(?![\\w-])", "g");
var css = "";
Array.prototype.forEach.call(document.styleSheets, function (s) {
  try { Array.prototype.forEach.call(s.cssRules, function (r) { css += r.cssText.replace(rx, function (_, c) { return "." + map[c]; }) + "\n"; }); s.disabled = true; } catch (e) {}
});
var st = document.createElement("style"); st.textContent = css; document.head.appendChild(st);
Array.prototype.forEach.call(document.querySelectorAll("[class]"), function (el) {
  el.className = el.className.split(/\s+/).map(function (c) { return map[c] || c; }).join(" ");
});
