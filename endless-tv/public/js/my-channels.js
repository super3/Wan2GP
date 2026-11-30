// My channels: the personal-channels waitlist (Clerk keeps it), and the channels on air as examples of one idea each.
/* global Analytics, Api, Auth */
(function () {
  const $ = (id) => document.getElementById(id);
  const IDEAS = {  // the sentence each channel started as
    doodle: 'Original cartoon shorts in a 90s TV style',
    'laugh-track': 'Stand-up comedy at an open mic night',
    'riverside-news': 'A local news anchor with the day’s top stories',
    drift: 'A fire crackling on a quiet night, nothing else',
  };
  const on = Auth.enabled(location.hostname, Auth.KEY);

  function showDone(title, body) {
    if (title) $('doneTitle').textContent = title;
    if (body) $('doneBody').textContent = body;
    $('waitlist').hidden = true;
    $('waitlistDone').hidden = false;
  }

  function note(text, isError) {
    $('waitlistNote').textContent = text;
    $('waitlistNote').classList.toggle('error', Boolean(isError));
  }

  $('waitlist').addEventListener('submit', async (event) => {
    event.preventDefault();
    if (!on) {  // the Railway host or a TV: the waitlist is on sitback.tv
      location.href = `${Auth.SITE}/my-channels`;
      return;
    }
    const email = $('waitlistEmail').value.trim();
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
      note('Please enter your email address.', true);
      $('waitlistEmail').focus();
      return;
    }
    const button = $('waitlistButton');
    button.disabled = true;
    note('Joining…', false);
    try {
      const clerk = await Auth.load(window, Auth.KEY);
      await clerk.joinWaitlist({ emailAddress: email });
      Analytics.track('waitlist-join', { ok: true });
      showDone();
    } catch (error) {
      Analytics.track('waitlist-join', { ok: false });
      note(Auth.errorMessage(error), true);
      button.disabled = false;
    }
  });

  // signed in already: the waitlist is behind them
  if (on) {
    setTimeout(async () => {
      try {
        const clerk = await Auth.load(window, Auth.KEY);
        if (clerk.user) showDone('You’re signed in', 'Personal channels are on their way; we’ll email you when yours can go on air.');
      } catch (error) {
        // no Clerk: the form still says so when it's used
      }
    }, 1500);
  }

  async function renderIdeas() {
    let data;
    try {
      data = await Api.channels(location.hostname, fetch.bind(window));
    } catch (error) {
      return;  // no examples, the page still works
    }
    const cards = data.channels.filter((c) => IDEAS[c.id] && c.poster).slice(0, 3).map((channel) => {
      const card = document.createElement('a');
      card.className = 'idea';
      card.href = Api.watchUrl(channel.id);
      card.addEventListener('click', () => Analytics.track('my-channels-example', { channel: channel.id }));
      const img = document.createElement('img');
      img.src = channel.poster;
      img.alt = `A frame from ${channel.name}`;
      const text = document.createElement('span');
      text.className = 'idea-body';
      const quote = document.createElement('span');
      quote.className = 'idea-quote';
      quote.textContent = `“${IDEAS[channel.id]}”`;
      const name = document.createElement('span');
      name.className = 'idea-channel';
      name.textContent = `${channel.name} · Channel ${channel.number}`;
      text.appendChild(quote);
      text.appendChild(name);
      card.appendChild(img);
      card.appendChild(text);
      return card;
    });
    if (!cards.length) return;
    cards.forEach((card) => $('ideas').appendChild(card));
    $('ideasSection').hidden = false;
  }
  renderIdeas();
})();
