const fs = require('fs');
const path = require('path');
const vm = require('vm');
const Auth = require('../public/js/auth');

beforeEach(() => Auth.reset());

test('in a browser (no module), it defines the Auth global', () => {
  const sandbox = {};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '..', 'public', 'js', 'auth.js'), 'utf8'), sandbox);
  expect(Object.keys(sandbox.Auth)).toEqual(Object.keys(Auth));
});

test('the publishable key names the Clerk Frontend API, clerk.sitback.tv, and its script', () => {
  expect(Auth.frontendApi(Auth.KEY)).toBe('clerk.sitback.tv');
  expect(Auth.scriptUrl(Auth.KEY)).toBe('https://clerk.sitback.tv/npm/@clerk/clerk-js@5/dist/clerk.browser.js');
  expect(Auth.frontendApi(`pk_test_${Buffer.from('happy-cat-1.clerk.accounts.dev$').toString('base64')}`)).toBe('happy-cat-1.clerk.accounts.dev');
  expect(Auth.frontendApi('')).toBe('');
  expect(Auth.frontendApi(undefined)).toBe('');
});

test('it decodes with the browser\'s atob', () => {
  const sandbox = { atob: (s) => Buffer.from(s, 'base64').toString('binary') };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '..', 'public', 'js', 'auth.js'), 'utf8'), sandbox);
  expect(sandbox.Auth.frontendApi(Auth.KEY)).toBe('clerk.sitback.tv');
});

test('a production key signs in on sitback.tv only; a development key anywhere; no key nowhere', () => {
  for (const host of ['sitback.tv', 'www.sitback.tv']) expect(Auth.enabled(host, Auth.KEY)).toBe(true);
  for (const host of ['wan2gp-production.up.railway.app', 'localhost', 'notsitback.tv', '', undefined]) expect(Auth.enabled(host, Auth.KEY)).toBe(false);
  expect(Auth.enabled('localhost', 'pk_test_abc')).toBe(true);
  expect(Auth.enabled('sitback.tv', '')).toBe(false);
});

function fakeWindow({ loads = true, existing = false } = {}) {
  const added = [];
  const win = {
    document: {
      querySelector: () => (existing ? {} : null),
      createElement: () => ({ attrs: {}, setAttribute(name, value) { this.attrs[name] = value; } }),
      head: {
        appendChild(script) {
          added.push(script);
          if (loads) setTimeout(() => { win.Clerk = { load: jest.fn(async () => {}), user: null }; }, 20);
        },
      },
    },
  };
  return { win, added };
}

test('load() adds Clerk\'s script once, waits for it, and loads it', async () => {
  const { win, added } = fakeWindow();
  const [a, b] = await Promise.all([Auth.load(win, Auth.KEY), Auth.load(win, Auth.KEY)]);
  expect(a).toBe(win.Clerk);
  expect(b).toBe(win.Clerk);
  expect(added).toHaveLength(1);
  expect(added[0].src).toBe(Auth.scriptUrl(Auth.KEY));
  expect(added[0].attrs['data-clerk-publishable-key']).toBe(Auth.KEY);
  expect(added[0].async).toBe(true);
  expect(win.Clerk.load).toHaveBeenCalledTimes(1);
  expect(win.Clerk.load).toHaveBeenCalledWith({ waitlistUrl: 'https://sitback.tv/my-channels' });
});

test('load() uses a Clerk script already on the page', async () => {
  const { win, added } = fakeWindow({ existing: true });
  win.Clerk = { load: jest.fn(async () => {}) };
  await expect(Auth.load(win, Auth.KEY)).resolves.toBe(win.Clerk);
  expect(added).toHaveLength(0);
});

test('when Clerk never loads, load() fails, and a later call tries again', async () => {
  const { win, added } = fakeWindow({ loads: false });
  await expect(Auth.load(win, Auth.KEY, 120)).rejects.toThrow('Sign-in could not load');
  await new Promise((resolve) => setTimeout(resolve, 0));
  win.Clerk = { load: async () => {} };
  await expect(Auth.load(win, Auth.KEY)).resolves.toBe(win.Clerk);
  expect(added).toHaveLength(2);
});

test('error messages: Clerk\'s own, else the error\'s, else a general one', () => {
  expect(Auth.errorMessage({ errors: [{ longMessage: 'Already on the waitlist.', message: 'short' }] })).toBe('Already on the waitlist.');
  expect(Auth.errorMessage({ errors: [{ message: 'short' }] })).toBe('short');
  expect(Auth.errorMessage(new Error('offline'))).toBe('offline');
  expect(Auth.errorMessage({ errors: [] })).toBe('Something went wrong. Please try again.');
  expect(Auth.errorMessage(null)).toBe('Something went wrong. Please try again.');
});
