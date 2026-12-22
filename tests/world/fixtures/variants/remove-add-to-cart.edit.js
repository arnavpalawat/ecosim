/* ecosim-edit
{"name": "remove-add-to-cart", "description": "Mechanical check: the Add to cart button is gone.", "kind": "mechanical", "expected": "worse", "pages": ["/products/*.html"]}
*/
var b = document.getElementById("add-to-cart");
if (b) b.remove();
