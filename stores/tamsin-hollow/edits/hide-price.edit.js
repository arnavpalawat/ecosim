/* ecosim-edit
{"name": "hide-price", "kind": "defect", "expected": "worse", "pages": ["/products/*.html"],
 "description": "Defect (4b behavioural): the price next to the title and the price column of the 'Prices by option' table are hidden with CSS. Nothing is added; the nodes stay in the DOM, so the store's own script keeps updating them (cart totals stay correct) and the price stays hidden after another option is chosen."}
*/
if (!document.getElementById("ecosim-hide-price")) {
  var st = document.createElement("style");
  st.id = "ecosim-hide-price";
  st.textContent = "#price{display:none !important}" +
    "#price-table th:nth-child(3),#price-table td:nth-child(3){display:none !important}";
  document.head.appendChild(st);
}
