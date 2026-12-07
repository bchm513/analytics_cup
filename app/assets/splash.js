/* Start-up screen: fades out once the app has rendered and the first plays are listed (or after 25 s at most),
   and stays at least 1.2 s so it doesn't flash. Purely cosmetic. */
(function () {
  const t0 = Date.now(), MIN_MS = 1200, MAX_MS = 25000;
  function ready() {
    if (!document.querySelector(".shell") || document.querySelector("._dash-loading")) return false;
    // a list with rows (team plays, movements or review cases) means the first callbacks have answered
    return !!document.querySelector("#teamplays tbody tr td, #plays tbody tr td, #reviewcases tbody tr td");
  }
  function check() {
    const s = document.getElementById("splash");
    if (!s) return;
    const waited = Date.now() - t0;
    if ((ready() && waited >= MIN_MS) || waited >= MAX_MS) {
      s.classList.add("done");
      setTimeout(() => s.remove(), 700);
      return;
    }
    setTimeout(check, 200);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", check); else check();
})();
