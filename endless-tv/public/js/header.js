// The header's account controls, on the guide and on My channels: My channels and Join waitlist, then Sign in or, once
// signed in, Clerk's account menu. Clerk loads a moment after the page, so the guide's video starts first. Off sitback.tv
// (the Railway host, a TV) sign-in can't work, so the links lead to sitback.tv's My channels page instead.
/* global Analytics, Auth */
(function () {
  const $ = (id) => document.getElementById(id);
  const myChannels = $('myChannels');
  const join = $('joinWaitlist');
  const signIn = $('signIn');
  const account = $('account');
  if (!myChannels) return;
  const on = Auth.enabled(location.hostname, Auth.KEY);
  if (!on) {
    myChannels.href = `${Auth.SITE}/my-channels`;
    if (join) join.href = `${Auth.SITE}/my-channels`;
  }
  myChannels.hidden = false;
  if (join) {
    join.hidden = false;
    join.addEventListener('click', () => Analytics.track('waitlist-open', { from: 'header' }));
  }
  myChannels.addEventListener('click', () => Analytics.track('my-channels', { from: 'header' }));
  if (!on) return;

  signIn.addEventListener('click', async () => {
    Analytics.track('sign-in-open', { page: document.body.getAttribute('data-page') });
    try {
      const clerk = await Auth.load(window, Auth.KEY);
      clerk.openSignIn({ afterSignInUrl: location.href, afterSignUpUrl: location.href });
    } catch (error) {
      signIn.textContent = 'Sign-in unavailable';
    }
  });

  setTimeout(async () => {
    try {
      const clerk = await Auth.load(window, Auth.KEY);
      if (clerk.user) {
        account.hidden = false;
        clerk.mountUserButton(account);
        if (join) join.hidden = true;  // already in
      } else {
        signIn.hidden = false;
      }
    } catch (error) {
      // Clerk didn't load: no sign-in for now; the waitlist page says so when it's used
    }
  }, 1500);
})();
