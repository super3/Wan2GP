// The header's My channels and Join waitlist links, on the guide and on My channels. The waitlist is Clerk's, which works
// on sitback.tv only, so off it (the Railway host, a TV) both links lead to sitback.tv's My channels page.
/* global Analytics, Auth */
(function () {
  const $ = (id) => document.getElementById(id);
  const myChannels = $('myChannels');
  const join = $('joinWaitlist');
  if (!myChannels) return;
  if (!Auth.enabled(location.hostname, Auth.KEY)) {
    myChannels.href = `${Auth.SITE}/my-channels`;
    if (join) join.href = `${Auth.SITE}/my-channels`;
  }
  myChannels.hidden = false;
  myChannels.addEventListener('click', () => Analytics.track('my-channels', { from: 'header' }));
  if (join) {
    join.hidden = false;
    join.addEventListener('click', () => Analytics.track('waitlist-open', { from: 'header' }));
  }
})();
