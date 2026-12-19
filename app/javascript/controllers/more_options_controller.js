import { Controller } from "@hotwired/stimulus"

// The folded part of the chore form. The browser can't point at a wrong field
// inside closed details (it then silently refuses to send), so open them first.
// What only matters for a repeating chore is hidden, and not sent, for "Once".
export default class extends Controller {
  static targets = ["details", "repeat", "repeating"]

  connect() {
    this.sync()
  }

  open(event) {
    if (this.detailsTarget.contains(event.target)) this.detailsTarget.open = true
  }

  sync() {
    const once = this.repeatTarget.value === "none"
    this.repeatingTarget.hidden = once
    this.repeatingTarget.disabled = once
  }
}
