/* ecosim-edit
{"name": "rename-classes", "kind": "neutral", "expected": "none", "pages": ["/products/*.html"],
 "description": "Neutral (4c): every CSS class gets an 'x-' prefix, in the DOM and in the stylesheet selectors (including inside @media), so the page renders identically. Two classes are kept because the store's own script depends on them by name: 'option-select' (it finds the option selects with it) and 'selected' (it toggles it on the price table row). Elements the store's script adds later, and class changes it makes, are renamed by a MutationObserver."}
*/
if (!document.documentElement.hasAttribute("data-ecosim-renamed")) {
  document.documentElement.setAttribute("data-ecosim-renamed", "1");
  var KEEP = { "option-select": 1, "selected": 1 };
  var PREFIX = "x-";
  var renameToken = function (c) { return (!c || KEEP[c] || c.indexOf(PREFIX) === 0) ? c : PREFIX + c; };
  var renameEl = function (el) {
    if (!el.classList || !el.classList.length) return;
    var old = el.getAttribute("class");
    var next = old.split(/\s+/).map(renameToken).join(" ");
    if (next !== old) el.setAttribute("class", next);
  };
  var renameTree = function (root) {
    if (root.nodeType !== 1) return;
    renameEl(root);
    Array.prototype.forEach.call(root.querySelectorAll("[class]"), renameEl);
  };
  var classRx = /\.(-?[_a-zA-Z][\w-]*)/g;
  var renameRules = function (rules) {
    Array.prototype.forEach.call(rules, function (r) {
      if (r.selectorText) {
        var s = r.selectorText.replace(classRx, function (m, c) { return "." + renameToken(c); });
        if (s !== r.selectorText) r.selectorText = s;
      }
      if (r.cssRules) renameRules(r.cssRules);
    });
  };
  Array.prototype.forEach.call(document.styleSheets, function (sheet) {
    try { renameRules(sheet.cssRules); } catch (e) { /* cross-origin sheet: none in the store */ }
  });
  renameTree(document.documentElement);
  new MutationObserver(function (muts) {
    muts.forEach(function (m) {
      if (m.type === "attributes") renameEl(m.target);
      else Array.prototype.forEach.call(m.addedNodes, renameTree);
    });
  }).observe(document.documentElement, { subtree: true, childList: true, attributes: true, attributeFilter: ["class"] });
}
