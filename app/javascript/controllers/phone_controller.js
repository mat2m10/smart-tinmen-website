import { Controller } from "@hotwired/stimulus"

// Notifications on a phone go to whoever is signed in there: every signed-in
// page hands this phone's push subscription, if it has one, to the server.
// Signing in always loads a new page, so once per full page load is enough.
export default class extends Controller {
  async connect() {
    try {
      const registration = await navigator.serviceWorker?.getRegistration("/household")
      const subscription = await registration?.pushManager?.getSubscription()
      if (subscription) await keepPhone(subscription)
    } catch {
      // Offline, or no push on this browser: the next page tries again.
    }
  }
}

let kept

// Saves at most once per page load; a failed save may be tried again.
export function keepPhone(subscription) {
  if (kept?.endpoint !== subscription.endpoint) {
    const attempt = { endpoint: subscription.endpoint, saving: savePhone(subscription) }
    attempt.saving.catch(() => { if (kept === attempt) kept = undefined })
    kept = attempt
  }
  return kept.saving
}

export async function savePhone(subscription) {
  const response = await fetch("/household/push_subscription", { method: "POST", headers: jsonHeaders(), body: JSON.stringify({ subscription: subscription.toJSON() }) })
  if (!response.ok) throw new Error("save failed")
}

export function jsonHeaders() {
  return { "Content-Type": "application/json", "X-CSRF-Token": document.querySelector("meta[name=csrf-token]")?.content }
}
