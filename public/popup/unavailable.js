// The background passes the reason as a query parameter; without one the page's own
// default text stands.
const reason = new URLSearchParams(location.search).get("reason");
if (reason) {
  document.getElementById("reason").textContent = reason;
}
