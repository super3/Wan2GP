// Umami analytics (cloud.umami.is). Its script is written for newer browsers (optional chaining needs Chromium 80), so an
// older TV skips it instead of failing on it; String.prototype.replaceAll (Chromium 85, Firefox 77, Safari 13.1) marks a
// browser new enough. Umami counts each page, and each channel change on the watch page (it follows replaceState).
(function () {
  if (!String.prototype.replaceAll) return;
  var script = document.createElement('script');
  script.defer = true;
  script.src = 'https://cloud.umami.is/script.js';
  script.setAttribute('data-website-id', '87715239-8207-42e5-991b-a389f71da07f');
  document.head.appendChild(script);
})();
