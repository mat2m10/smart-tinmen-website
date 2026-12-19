import { Controller } from "@hotwired/stimulus"

// Tappable answers for a field: tapping a chip fills the field, and the chip
// that matches its value is highlighted. With an "other" chip the field itself
// stays hidden in its box until none of the chips will do.
export default class extends Controller {
  static targets = ["input", "chip", "other", "box"]

  connect() {
    this.sync()
    if (this.hasOtherTarget) this.typing = !this.chipTargets.some((chip) => this.matches(chip))
  }

  pick(event) {
    this.inputTarget.value = event.params.value
    this.typing = false
    this.sync()
  }

  type() {
    if (this.boxTarget.hidden) this.inputTarget.value = ""
    this.typing = true
    this.sync()
    this.inputTarget.focus()
  }

  sync() {
    this.chipTargets.forEach((chip) => chip.setAttribute("aria-pressed", String(this.matches(chip))))
  }

  set typing(value) {
    if (!this.hasOtherTarget) return
    this.otherTarget.setAttribute("aria-pressed", String(value))
    this.boxTarget.hidden = !value
  }

  // Read from the attribute: Stimulus turns a value like "2026" into a number.
  matches(chip) {
    return chip.dataset.choiceValueParam.toLowerCase() === this.inputTarget.value.trim().toLowerCase()
  }
}
