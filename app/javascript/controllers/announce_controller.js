import { Controller } from "@hotwired/stimulus"

// Reads the message bar out to screen readers. A region that arrives already
// filled is often not read, so the text goes into one that stays in the page
// (#hh-live in the household layout), a moment after it was emptied.
export default class extends Controller {
  static targets = [ "text" ]

  connect() {
    this.say("")
    this.timer = setTimeout(() => this.say(this.textTarget.textContent.trim()), 150)
  }

  disconnect() {
    clearTimeout(this.timer)
    this.say("")
  }

  say(text) {
    const region = document.getElementById("hh-live")
    if (region) region.textContent = text
  }
}
