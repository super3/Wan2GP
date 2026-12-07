// Umami analytics (cloud.umami.is). Its script is written for newer browsers (optional chaining needs Chromium 80), so an
// older TV skips it instead of failing on it; String.prototype.replaceAll (Chromium 85, Firefox 77, Safari 13.1) marks a
// browser new enough. Umami counts each page, and each channel change on the watch page (it follows replaceState).
//
// Analytics.track(name, data) reports a click or a milestone as an Umami event; it does nothing where Umami isn't loaded (an
// older TV, an ad blocker). The events (`channel` is a channel id, `page` is guide or watch):
//   guide-show      a show in the guide grid     channel, show, when (now / later / earlier)
//   guide-channel   a channel's logo in the grid channel
//   watch-now       the guide's Watch button or video   channel, show, from (button / video)
//   genre-filter    a genre chip                 genre
//   sound           sound on or off              page, channel, on, from (the guide: button / icon)
//   fullscreen      full screen turned on        page, channel
//   discord         Join our Discord             page
//   channel-change  channel up / down            from, to, how (button / key)
//   back-to-guide   the watch page's back arrow  channel
//   watching        1, 5, 15, 30, 60 minutes watched on one channel in one go   channel, minutes, page
//   watch-time      time watched since the last report, sent on a channel switch or when the page is hidden or left
//                   (5 s or more), and while watching (after 15, 30 and 60 s, then every 5 minutes)
//                   channel, seconds, withSound, page   (watchtime.js: on the guide's player and the watch page)
//   playback-refused  the browser refused to start a clip: kind 'sound' (it plays muted instead) or 'play' (nothing
//                   plays until a tap)   page, channel, kind   (player.js)
//   first-frame     the page's first video frame is on screen (a slow connection shows the channel's still until then)
//                   page, channel, ms (since the page began loading), loadMs (since the player began loading the clip),
//                   background (the tab was hidden meanwhile), net (the browser's connection rating, Chromium only)
//   no-first-frame  the viewer left or hid the tab before the first frame   page, channel, ms, net   (player.js)
//   my-channels     the header's My channels link   from
//   waitlist-open   the header's Join waitlist button   from
//   waitlist-join   the waitlist form sent to Clerk   ok (true / false)
//   my-channels-example   an example channel on My channels   channel
window.Analytics = {
  // Events from before Umami's script has loaded (a fast first frame can beat it) wait in `queue` until it has.
  queue: [],
  track: function (name, data) {
    try {
      if (window.umami && typeof window.umami.track === 'function') window.umami.track(name, data);
      else if (Analytics.queue.length < 20) Analytics.queue.push([name, data]);
    } catch (error) {}  // analytics never gets in the way of watching
  },
  // The connection as the browser rates it (Chromium only: '4g', '3g', ...), for the first-frame events.
  net: function () {
    var c = navigator.connection;
    return (c && c.effectiveType) || 'unknown';
  },
};

(function () {
  if (!String.prototype.replaceAll) return;
  var script = document.createElement('script');
  script.defer = true;
  script.src = 'https://cloud.umami.is/script.js';
  script.setAttribute('data-website-id', '87715239-8207-42e5-991b-a389f71da07f');
  script.onload = function () {
    var waiting = Analytics.queue.splice(0);
    for (var i = 0; i < waiting.length; i++) Analytics.track(waiting[i][0], waiting[i][1]);
  };
  document.head.appendChild(script);
})();
