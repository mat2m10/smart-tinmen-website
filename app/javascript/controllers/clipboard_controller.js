import { Controller } from "@hotwired/stimulus"

const RESET_AFTER = 2500 // ms before the button shows its own label again

// Copies the email address to the clipboard; falls back to selecting it.
// The result is written to a visually hidden status region so screen readers
// announce it (a changed button label on its own often is not).
export default class extends Controller {
  static targets = [ "source", "button", "status" ]

  connect() {
    this.label = this.buttonTarget.textContent
  }

  disconnect() {
    clearTimeout(this.timer)
  }

  copy() {
    const text = this.sourceTarget.textContent.trim()
    if (!navigator.clipboard) { this.select(); return }
    navigator.clipboard.writeText(text)
      .then(() => this.show("Copied", "Address copied."))
      .catch(() => this.select())
  }

  select() {
    const range = document.createRange()
    range.selectNodeContents(this.sourceTarget)
    const selection = window.getSelection()
    selection.removeAllRanges()
    selection.addRange(range)
    this.show("Selected", "Address selected. Copy it with your keyboard.")
  }

  show(label, message) {
    this.buttonTarget.textContent = label
    if (this.hasStatusTarget) {
      // Clear first so the same message is announced again on a second copy.
      this.statusTarget.textContent = ""
      requestAnimationFrame(() => { this.statusTarget.textContent = message })
    }
    clearTimeout(this.timer)
    this.timer = setTimeout(() => {
      this.buttonTarget.textContent = this.label
      if (this.hasStatusTarget) this.statusTarget.textContent = ""
    }, RESET_AFTER)
  }
}
