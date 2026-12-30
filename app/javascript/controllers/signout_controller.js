import { Controller } from "@hotwired/stimulus"

// Signing out stops the notifications on this phone. On the sign-out buttons
// it fills in this phone's push endpoint, so the server can forget it. On the
// login page right after signing out it drops the subscription in the browser,
// so the next person to sign in here starts with notifications off.
export default class extends Controller {
  static values = { forget: Boolean }

  async connect() {
    try {
      const registration = await navigator.serviceWorker?.getRegistration("/household")
      const subscription = await registration?.pushManager?.getSubscription()
      if (!subscription) return
      if (this.forgetValue) await subscription.unsubscribe()
      else this.element.querySelector("input[name=endpoint]").value = subscription.endpoint
    } catch {
      // No push on this browser: there is nothing to stop.
    }
  }
}
