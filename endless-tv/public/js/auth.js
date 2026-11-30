// Sign-in and the personal-channels waitlist, with Clerk (as llmjob does): Clerk keeps the accounts and the waitlist, and
// its own script (from the Frontend API the publishable key names, clerk.sitback.tv) draws the sign-in window. A production
// key works on its own domain only, so sign-in and the waitlist are on sitback.tv; elsewhere (the Railway host, a TV) the
// pages send people there. Runs in the browser and, for the tests, in Node.
(function (root, factory) {
  const auth = factory();
  /* istanbul ignore else -- the browser path, tested by running this file in a sandbox (auth.test.js) */
  if (typeof module === 'object' && module.exports) module.exports = auth;
  else root.Auth = auth;
})(this, function () {
  const KEY = 'pk_live_Y2xlcmsuc2l0YmFjay50diQ';  // public: it only names the Clerk instance
  const SITE = 'https://sitback.tv';

  // The Clerk Frontend API host a publishable key names ("pk_live_" + base64 of "clerk.sitback.tv$").
  function frontendApi(key) {
    const encoded = String(key || '').split('_')[2] || '';
    return atob(encoded).replace(/\$$/, '');  // atob: every browser, and Node 16+
  }

  // Whether sign-in works on a page on `hostname`: a production key only on its own domain, a development key anywhere.
  function enabled(hostname, key) {
    if (!key) return false;
    return /^pk_test_/.test(key) || /(^|\.)sitback\.tv$/.test(hostname || '');
  }

  function scriptUrl(key) {
    return `https://${frontendApi(key)}/npm/@clerk/clerk-js@5/dist/clerk.browser.js`;
  }

  // Loads Clerk once (its script added to the page), waits for it and for Clerk.load(); resolves to window.Clerk.
  let loading = null;
  function load(win, key, timeoutMs) {
    if (!loading) {
      loading = (async () => {
        const doc = win.document;
        if (!doc.querySelector('script[data-clerk-publishable-key]')) {
          const script = doc.createElement('script');
          script.async = true;
          script.crossOrigin = 'anonymous';
          script.setAttribute('data-clerk-publishable-key', key);
          script.src = scriptUrl(key);
          doc.head.appendChild(script);
        }
        const until = Date.now() + (timeoutMs || 10000);
        while (!win.Clerk) {
          if (Date.now() > until) throw new Error('Sign-in could not load. Please try again.');
          await new Promise((resolve) => setTimeout(resolve, 50));
        }
        await win.Clerk.load({ waitlistUrl: `${SITE}/my-channels` });  // the sign-in window's Join waitlist leads to our page
        return win.Clerk;
      })();
      loading.catch(() => { loading = null; });  // a later call tries again
    }
    return loading;
  }

  function reset() {
    loading = null;
  }

  // What to tell the viewer when Clerk refuses (its errors carry a longMessage), or anything else fails.
  function errorMessage(error) {
    const first = error && error.errors && error.errors[0];
    return (first && (first.longMessage || first.message)) || (error && error.message) || 'Something went wrong. Please try again.';
  }

  return { KEY, SITE, frontendApi, enabled, scriptUrl, load, reset, errorMessage };
});
