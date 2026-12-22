/* ecosim-edit
{"name": "pricing-below-fold", "kind": "defect", "expected": "worse", "pages": ["/products/*.html"],
 "description": "Defect (4b behavioural): the price and the option, quantity and Add to cart block (the form) are moved to a new unlabelled section after the description, the 'Prices by option' table, the shipping note and the reviews. Same content and same script behaviour (the nodes are moved, not copied); only lower on the page. The 'Prices by option' table is not moved: it already sits below the fold."}
*/
if (!document.getElementById("buy-box")) {
  var price = document.getElementById("price");
  var form = document.getElementById("product-form");
  var reviews = document.getElementById("reviews");
  if (price && form && reviews) {
    var box = document.createElement("section");
    box.className = "block";
    box.id = "buy-box";
    box.appendChild(price);
    box.appendChild(form);
    reviews.parentNode.insertBefore(box, reviews.nextSibling);
  }
}
