// Anonymous counts of visits and opened outbound links. See ANALYTICS.md.
// A module, so it never delays the page. If PostHog is blocked or fails, nothing else notices.
const PRODUCTION = 'gpu-tester.pages.dev';
const TOKEN = 'phc_y9oSDn6H5Pmiua7j6udXSUzDN4k74rN33HUFZdEP42L6'; // public by design
const OWN_DEVICE = 'own-device';

/** /?me stops counting this browser and /?me=off counts it again. Stored, so one visit per device is enough. */
function isOwnDevice() {
  const url = new URL(location.href), me = url.searchParams.get('me');
  let own = false, stored = true;
  try {
    if (me === 'off') localStorage.removeItem(OWN_DEVICE);
    else if (me !== null) localStorage.setItem(OWN_DEVICE, 'true');
    own = localStorage.getItem(OWN_DEVICE) !== null;
  } catch {
    stored = false; // Storage can be blocked. Count other visits as usual, but not this one if it asked not to be.
    own = me !== null && me !== 'off';
  }
  if (me !== null) {
    url.searchParams.delete('me');
    history.replaceState(history.state, '', url);
    alert(!stored ? 'This browser blocks storage, so the choice could not be saved.'
      : own ? 'Visits from this browser are no longer counted.' : 'Visits from this browser are counted again.');
  }
  return own;
}

async function loadPostHog() {
  try {
    const { default: posthog } = await import('./posthog-1.455.0.js');
    posthog.init(TOKEN, {
      api_host: 'https://us.i.posthog.com',
      capture_pageview: 'history_change',
      capture_pageleave: false,
      autocapture: false,
      disable_session_recording: true,
      disable_surveys: true,
      advanced_disable_flags: true,
      person_profiles: 'never',
      persistence: 'localStorage',
    });
    return posthog;
  } catch {
    return null;
  }
}

if (location.hostname === PRODUCTION && !isOwnDevice()) {
  const client = loadPostHog();
  // Shortcuts call link.click(), so they arrive here as clicks too. A middle click is an auxclick instead, never both.
  const onOpen = e => {
    const link = e.target.closest?.('a[href]');
    if (!link || (e.type === 'auxclick' && e.button !== 1)) return;
    if (link.protocol !== 'mailto:' && (!link.protocol.startsWith('http') || link.origin === location.origin)) return;
    const name = link.dataset.link || link.hostname || 'email';
    // Sent right away, because the click may be about to close this page.
    client.then(posthog => posthog?.capture('link_opened', { link: name }, { send_instantly: true, transport: 'sendBeacon' })).catch(() => {});
  };
  addEventListener('click', onOpen);
  addEventListener('auxclick', onOpen);
}
