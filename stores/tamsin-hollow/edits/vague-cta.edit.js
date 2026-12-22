/* ecosim-edit
{"name": "vague-cta", "kind": "defect", "expected": "worse", "pages": ["/products/*.html"],
 "description": "Defect (4b behavioural): the Add to cart button reads 'Continue'. Stores with step-based or minimal checkouts really ship a bare 'Continue' on the primary product button (it is also the default label of many themes' multi-step forms), so it is plausible, yet it no longer says that the click adds the item to the cart. The button keeps its id, class and behaviour, and only its label changes. No new facts."}
*/
var btn = document.getElementById("add-to-cart");
if (btn) {
  var LABEL = "Continue";
  var apply = function () { if (btn.textContent !== LABEL) btn.textContent = LABEL; };
  apply();
  new MutationObserver(apply).observe(btn, { childList: true, characterData: true, subtree: true });
}
