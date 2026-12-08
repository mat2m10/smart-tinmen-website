import { Controller } from "@hotwired/stimulus"

// Cookie-free aggregate counter (ST-16): tells POST /count that something
// happened, nothing more. The body is only the key; the server adds one to
// today's count for it. No cookie, no id, same origin only (CSP connect-src 'self').
//
//   <a data-action="count#hit" data-count-key-param="start_project_click">
//   field-lab:sown->count#fieldLabSow   (counted once per page load)
const KEYS = new Set([ "start_project_click", "mail_link_click", "copy_address_click", "field_lab_sow" ])

export default class extends Controller {
  hit({ params: { key } }) {
    this.send(key)
  }

  fieldLabSow() {
    if (this.sown) return
    this.sown = true
    this.send("field_lab_sow")
  }

  send(key) {
    if (!KEYS.has(key)) return
    const body = new URLSearchParams({ key })
    // sendBeacon survives leaving the page (the mail link); fetch keepalive is the fallback.
    if (navigator.sendBeacon && navigator.sendBeacon("/count", body)) return
    fetch("/count", { method: "POST", keepalive: true, credentials: "omit", body }).catch(() => {})
  }
}
