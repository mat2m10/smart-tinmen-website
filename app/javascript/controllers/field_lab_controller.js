import { Controller } from "@hotwired/stimulus"

// Field Lab: a top-down toy simulation illustrating a weeding robot's
// perception-and-control loop. Crops are never removed. Nothing here is a real model: plants,
// detections and confidence values are all generated below.
//
// World units: the field is W x H. Crop rows run left to right; the robot
// drives them boustrophedon-style (along a row, turn, back along the next).

const W = 180
const H = 110
const ROWS = [ 15, 35, 55, 75, 95 ]
const BAND = 8                          // weeds grow up to this far from a row
const CROP_X0 = 20, CROP_X1 = 160, CROP_STEP = 10
const FIELD_X0 = 14, FIELD_X1 = 166, FIELD_Y0 = 5, FIELD_Y1 = 105
const LANE_X0 = 6, LANE_X1 = 174
const SPEED = 16                        // units per second
const CAM_NEAR = 6, CAM_FAR = 22, CAM_HALF = 10    // camera footprint, robot frame
const TRIGGER = CAM_FAR - 5                         // stop once a weed is this close
const CAM_PAD = 2.5                                 // camera image shows a little past the footprint
const CAM_W = 2 * (CAM_HALF + CAM_PAD), CAM_H = CAM_FAR - CAM_NEAR + 2 * CAM_PAD
const DETECT_TIME = 0.45, TREAT_TIME = 0.4
// New weeds sprout more slowly the more there are. The robot meets each weed
// about once per pass (~1 min), so it keeps ahead and the field settles at a
// handful of weeds (simulated: 10 at start, ~6 after a minute). Visitors can still sow up to MAX_WEEDS by hand.
const MAX_WEEDS = 45, GROW_BASE = 2.5, GROW_SOFT = 3
const growEvery = (n) => GROW_BASE * (1 + n / GROW_SOFT)
const CELL = 4
const NX = Math.round((FIELD_X1 - FIELD_X0) / CELL)
const NY = Math.round((FIELD_Y1 - FIELD_Y0) / CELL)
const DT = 1 / 60

const rand = (a, b) => a + Math.random() * (b - a)
const conf = (a, b) => Math.round(rand(a, b) * 100) / 100
const clamp = (v, a, b) => Math.min(b, Math.max(a, v))

// Boustrophedon path as a list of straight segments.
function buildPath() {
  const pts = []
  ROWS.forEach((y, i) => {
    if (i % 2 === 0) pts.push([ LANE_X0, y ], [ LANE_X1, y ])
    else pts.push([ LANE_X1, y ], [ LANE_X0, y ])
  })
  const segs = []
  let total = 0
  for (let i = 0; i < pts.length - 1; i++) {
    const [ x0, y0 ] = pts[i], [ x1, y1 ] = pts[i + 1]
    const len = Math.hypot(x1 - x0, y1 - y0)
    segs.push({ x0, y0, x1, y1, len, start: total, turn: y0 !== y1 })
    total += len
  }
  return { segs, total }
}
const PATH = buildPath()

export default class extends Controller {
  static targets = [ "field", "camera", "removed", "covered", "state", "toggle", "status" ]

  connect() {
    this.reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches
    this.paused = this.reduced
    this.visible = false
    this.raf = null
    this.shown = {}
    this.dpr = 1

    this.readColors()
    this.newField()
    this.syncToggle()

    this.resizer = new ResizeObserver(() => this.resize())
    this.resizer.observe(this.fieldTarget)
    this.resizer.observe(this.cameraTarget)

    this.observer = new IntersectionObserver((entries) => {
      this.visible = entries.some((e) => e.isIntersecting)
      this.syncLoop()
    }, { rootMargin: "80px" })
    this.observer.observe(this.element)

    this.onVisibility = () => this.syncLoop()
    document.addEventListener("visibilitychange", this.onVisibility)

    this.scheme = window.matchMedia("(prefers-color-scheme: dark)")
    this.onScheme = () => { this.readColors(); this.render() }
    this.scheme.addEventListener("change", this.onScheme)

    if (document.fonts) document.fonts.ready.then(() => { if (this.element.isConnected) this.render() })
    this.element.dataset.fieldLabReady = ""
  }

  disconnect() {
    this.stop()
    this.resizer?.disconnect()
    this.observer?.disconnect()
    document.removeEventListener("visibilitychange", this.onVisibility)
    this.scheme?.removeEventListener("change", this.onScheme)
    delete this.element.dataset.fieldLabReady
  }

  // ── Actions ──────────────────────────────────────────────

  sow(event) {
    const rect = this.fieldTarget.getBoundingClientRect()
    const x = (event.clientX - rect.left) / rect.width * W
    const y = (event.clientY - rect.top) / rect.height * H
    const planted = this.plantWeed(x, y)
    this.render()
    // Only a weed that was actually planted counts (once per page load, count_controller.js).
    if (planted) this.dispatch("sown")
  }

  sowFive() {
    let n = 0
    for (let i = 0; i < 5; i++) if (this.spawnWeed()) n++
    this.say(n === 5 ? "Sowed 5 weeds." : `Sowed ${n} weeds: the field is full.`)
    this.render()
    if (n > 0) this.dispatch("sown")
  }

  toggle() {
    this.paused = !this.paused
    this.syncToggle()
    this.syncLoop()
    this.say(this.paused ? "Paused." : "Playing.")
    this.render()
  }

  step() {
    if (!this.paused) { this.paused = true; this.syncToggle(); this.syncLoop() }
    const from = this.mode()
    const removed = this.removed
    for (let t = 0; t < 3; t += DT) {
      this.update(DT)
      if (this.mode() !== from) break
    }
    this.render()
    this.say(this.stepMessage(removed))
  }

  // What a Step did, for the live region (the canvas and caption are not announced).
  stepMessage(removedBefore) {
    const r = this.robot
    if (r.mode === "detect") return "Step: weed detected, robot stopped."
    if (r.mode === "treat") return "Step: removing the weed."
    if (this.removed > removedBefore) return `Step: weed removed, ${this.removed} removed so far.`
    const covered = Math.round(this.coveredCount / (NX * NY) * 100)
    return `Step: ${r.turn ? "turning" : "driving"}, ${covered}% of the field covered.`
  }

  reset() {
    this.newField()
    this.say("Field reset.")
    this.render()
  }

  // ── Loop ─────────────────────────────────────────────────

  syncLoop() {
    const run = this.visible && !this.paused && !document.hidden
    if (run && !this.raf) {
      this.last = null
      this.raf = requestAnimationFrame((t) => this.tick(t))
    } else if (!run) {
      this.stop()
    }
  }

  stop() {
    if (this.raf) cancelAnimationFrame(this.raf)
    this.raf = null
  }

  tick(now) {
    const dt = this.last === null ? 0 : Math.min(0.05, (now - this.last) / 1000)
    this.last = now
    this.update(dt)
    this.render()
    this.raf = requestAnimationFrame((t) => this.tick(t))
  }

  syncToggle() {
    if (this.hasToggleTarget) this.toggleTarget.textContent = this.paused ? "Play" : "Pause"
  }

  say(text) {
    if (this.hasStatusTarget) this.statusTarget.textContent = text
  }

  // ── Simulation ───────────────────────────────────────────

  newField() {
    this.crops = []
    ROWS.forEach((y) => {
      for (let x = CROP_X0; x <= CROP_X1; x += CROP_STEP) {
        this.crops.push({ x: x + rand(-0.8, 0.8), y: y + rand(-0.6, 0.6), rot: rand(0, Math.PI), conf: conf(0.9, 0.99) })
      }
    })
    this.weeds = []
    this.removed = 0
    this.covered = new Uint8Array(NX * NY)
    this.coveredCount = 0
    this.pass = 1
    this.growTimer = 0
    this.robot = { d: 0, dir: 1, heading: 0, x: LANE_X0, y: ROWS[0], turn: false, mode: "drive", timer: 0, target: null }
    this.pose()
    this.robot.heading = this.robot.targetHeading

    if (this.reduced) {
      // A still, annotated frame: one weed just ahead, robot stopped on it.
      this.plantWeed(45, ROWS[0] + 5)
      for (let i = 0; i < 9; i++) this.spawnWeed()
      for (let t = 0; t < 10 && this.robot.mode !== "detect"; t += DT) this.update(DT, false)
      this.robot.timer = 0
    } else {
      for (let i = 0; i < 10; i++) this.spawnWeed()
    }
  }

  mode() { return this.robot.mode }

  freeSpot(x, y) {
    return this.crops.every((c) => Math.hypot(c.x - x, c.y - y) >= 5.5) &&
      this.weeds.every((w) => Math.hypot(w.x - x, w.y - y) >= 3)
  }

  addWeed(x, y) {
    this.weeds.push({ x, y, rot: rand(0, Math.PI), conf: conf(0.8, 0.97), age: 0, dying: 0 })
  }

  spawnWeed() {
    if (this.weeds.length >= MAX_WEEDS) return false
    for (let i = 0; i < 25; i++) {
      const x = rand(FIELD_X0 + 2, FIELD_X1 - 2)
      const y = ROWS[Math.floor(Math.random() * ROWS.length)] + rand(-BAND, BAND)
      if (this.freeSpot(x, y)) { this.addWeed(x, y); return true }
    }
    return false
  }

  // Sow where the visitor clicked, nudged into the nearest row band and to the
  // closest spot that keeps the same gap to crops and weeds as spawned weeds.
  plantWeed(px, py) {
    if (this.weeds.length >= MAX_WEEDS) { this.say("The field is full of weeds already."); return false }
    const x0 = clamp(px, FIELD_X0 + 2, FIELD_X1 - 2)
    const row = ROWS.reduce((a, b) => (Math.abs(b - py) < Math.abs(a - py) ? b : a))
    const y0 = clamp(py, row - BAND, row + BAND)
    for (let rad = 0; rad <= 8; rad += 0.5) {
      const n = rad === 0 ? 1 : Math.ceil(rad * 4)
      for (let i = 0; i < n; i++) {
        const a = i / n * Math.PI * 2
        const x = x0 + Math.cos(a) * rad, y = y0 + Math.sin(a) * rad
        if (x < FIELD_X0 + 2 || x > FIELD_X1 - 2 || Math.abs(y - row) > BAND) continue
        if (this.freeSpot(x, y)) { this.addWeed(x, y); return true }
      }
    }
    this.say("No room for a weed there.")
    return false
  }

  pose() {
    const r = this.robot
    const seg = PATH.segs.find((s) => r.d <= s.start + s.len) || PATH.segs[PATH.segs.length - 1]
    const t = (r.d - seg.start) / seg.len
    r.x = seg.x0 + (seg.x1 - seg.x0) * t
    r.y = seg.y0 + (seg.y1 - seg.y0) * t
    r.turn = seg.turn
    r.targetHeading = Math.atan2((seg.y1 - seg.y0) * r.dir, (seg.x1 - seg.x0) * r.dir)
  }

  toLocal(px, py) {
    const r = this.robot
    const dx = px - r.x, dy = py - r.y
    const c = Math.cos(r.heading), s = Math.sin(r.heading)
    return { f: dx * c + dy * s, l: -dx * s + dy * c }
  }

  inView(px, py, pad = 0) {
    const { f, l } = this.toLocal(px, py)
    return f >= CAM_NEAR - pad && f <= CAM_FAR + pad && Math.abs(l) <= CAM_HALF + pad
  }

  markCoverage() {
    const r = this.robot
    const reach = CAM_FAR + 1
    const i0 = Math.max(0, Math.floor((r.x - reach - FIELD_X0) / CELL))
    const i1 = Math.min(NX - 1, Math.floor((r.x + reach - FIELD_X0) / CELL))
    const j0 = Math.max(0, Math.floor((r.y - reach - FIELD_Y0) / CELL))
    const j1 = Math.min(NY - 1, Math.floor((r.y + reach - FIELD_Y0) / CELL))
    for (let j = j0; j <= j1; j++) {
      for (let i = i0; i <= i1; i++) {
        const k = j * NX + i
        if (this.covered[k]) continue
        if (this.inView(FIELD_X0 + (i + 0.5) * CELL, FIELD_Y0 + (j + 0.5) * CELL)) {
          this.covered[k] = 1
          this.coveredCount++
        }
      }
    }
  }

  update(dt, grow = true) {
    if (grow) {
      this.growTimer += dt
      if (this.growTimer >= growEvery(this.weeds.length)) { this.growTimer = 0; this.spawnWeed() }
    }
    this.weeds.forEach((w) => { w.age += dt })

    const r = this.robot
    // Turn smoothly towards the direction of travel.
    let diff = r.targetHeading - r.heading
    diff = Math.atan2(Math.sin(diff), Math.cos(diff))
    r.heading += diff * Math.min(1, dt * 7)

    if (r.mode === "drive") {
      r.d += SPEED * dt * r.dir
      if ((r.dir > 0 && r.d >= PATH.total) || (r.dir < 0 && r.d <= 0)) {
        r.d = clamp(r.d, 0, PATH.total)
        r.dir = -r.dir
        this.pass++
        this.covered.fill(0)
        this.coveredCount = 0
        if (this.raf) this.say(`Pass ${this.pass}: heading back over the field.`)
      }
      this.pose()
      this.markCoverage()
      const seen = this.weeds.filter((w) => !w.dying && this.inView(w.x, w.y) && this.toLocal(w.x, w.y).f <= TRIGGER)
      if (seen.length) {
        seen.sort((a, b) => this.toLocal(a.x, a.y).f - this.toLocal(b.x, b.y).f)
        r.target = seen[0]
        r.mode = "detect"
        r.timer = 0
      }
    } else if (r.mode === "detect") {
      r.timer += dt
      if (r.timer >= DETECT_TIME) { r.mode = "treat"; r.timer = 0; r.target.dying = 0.001 }
    } else if (r.mode === "treat") {
      r.timer += dt
      r.target.dying = Math.min(1, r.timer / TREAT_TIME)
      if (r.timer >= TREAT_TIME) {
        this.weeds = this.weeds.filter((w) => w !== r.target)
        this.removed++
        r.target = null
        r.mode = "drive"
        r.timer = 0
      }
    }
  }

  // ── Drawing ──────────────────────────────────────────────

  readColors() {
    const css = getComputedStyle(this.element)
    const v = (name, fallback) => css.getPropertyValue(name).trim() || fallback
    this.c = {
      paper: v("--paper", "#F1F4F3"), surface: v("--surface", "#FFFFFF"), ink: v("--ink", "#132321"),
      muted: v("--muted", "#556663"), line: v("--line", "#D3DCDA"), mint: v("--mint", "#8EE5D7"),
      wash: v("--mint-wash", "#DCF4EF"), teal: v("--teal", "#0D6B60"), rivet: v("--rivet", "#A9B8B5"),
      mono: v("--mono", "monospace")
    }
  }

  resize() {
    this.dpr = Math.min(window.devicePixelRatio || 1, 2)
    for (const canvas of [ this.fieldTarget, this.cameraTarget ]) {
      const w = canvas.clientWidth
      const h = w * (canvas === this.fieldTarget ? H / W : CAM_H / CAM_W)
      canvas.width = Math.round(w * this.dpr)
      canvas.height = Math.round(h * this.dpr)
    }
    this.render()
  }

  render() {
    if (!this.fieldTarget.width) return
    this.drawField()
    this.drawCamera()
    this.updateReadout()
  }

  updateReadout() {
    const r = this.robot
    const values = {
      removed: String(this.removed),
      covered: String(Math.round(this.coveredCount / (NX * NY) * 100)),
      state: r.mode === "detect" ? "weed detected" : r.mode === "treat" ? "removing weed"
        : this.paused ? "paused" : r.turn ? "turning" : "driving"
    }
    for (const [ key, value ] of Object.entries(values)) {
      if (this.shown[key] !== value) {
        this[`${key}Target`].textContent = value
        this.shown[key] = value
      }
    }
  }

  drawField() {
    const canvas = this.fieldTarget
    const ctx = canvas.getContext("2d")
    const cw = canvas.width / this.dpr
    const s = cw / W
    const c = this.c
    const px = 1 / s       // one CSS pixel in world units
    const r = this.robot

    ctx.setTransform(this.dpr * s, 0, 0, this.dpr * s, 0, 0)
    ctx.fillStyle = c.wash
    ctx.fillRect(0, 0, W, H)

    // Ground the camera has already seen this pass.
    ctx.fillStyle = c.surface
    ctx.globalAlpha = 0.55
    for (let j = 0; j < NY; j++) {
      for (let i = 0; i < NX; i++) {
        if (this.covered[j * NX + i]) ctx.fillRect(FIELD_X0 + i * CELL, FIELD_Y0 + j * CELL, CELL + 0.05, CELL + 0.05)
      }
    }
    ctx.globalAlpha = 1

    // Field edge and row lines.
    ctx.lineWidth = 1.2 * px
    ctx.strokeStyle = c.rivet
    ctx.setLineDash([ 4 * px, 4 * px ])
    ROWS.forEach((y) => { ctx.beginPath(); ctx.moveTo(FIELD_X0, y); ctx.lineTo(FIELD_X1, y); ctx.stroke() })
    ctx.setLineDash([])
    ctx.strokeStyle = c.line
    ctx.lineWidth = 1.5 * px
    this.roundRect(ctx, FIELD_X0 - 2, FIELD_Y0 - 1, FIELD_X1 - FIELD_X0 + 4, FIELD_Y1 - FIELD_Y0 + 2, 3)
    ctx.stroke()

    const lw = Math.max(1.1, Math.min(1.8, s * 0.42)) * px
    this.crops.forEach((p) => this.drawCrop(ctx, p.x, p.y, p.rot, 1, lw))
    this.weeds.forEach((w) => this.drawWeed(ctx, w.x, w.y, w.rot, this.weedScale(w), lw))

    this.drawRobot(ctx, lw)
    if (r.mode === "treat" && r.target) this.drawZap(ctx, r, r.target, px)

    // Detections, drawn in CSS pixels so labels stay crisp.
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0)
    // Crop labels live in the camera view; here they would crowd the row.
    this.crops.forEach((p) => {
      if (this.inView(p.x, p.y)) this.drawBox(ctx, p.x * s, p.y * s, 3.8 * s, "crop", p.conf, false, false)
    })
    this.weeds.forEach((w) => {
      if (!w.dying && this.inView(w.x, w.y)) this.drawBox(ctx, w.x * s, w.y * s, 3.2 * s, "weed", w.conf, true, w === r.target)
    })
    if (r.mode === "treat" && r.target) this.drawBox(ctx, r.target.x * s, r.target.y * s, 3.2 * s, "weed", r.target.conf, true, true)
  }

  drawCamera() {
    const canvas = this.cameraTarget
    const ctx = canvas.getContext("2d")
    const cw = canvas.width / this.dpr, ch = canvas.height / this.dpr
    const k = cw / CAM_W
    const c = this.c
    const r = this.robot
    const toScreen = (x, y) => {
      const { f, l } = this.toLocal(x, y)
      return { sx: cw / 2 + l * k, sy: (CAM_FAR + CAM_PAD - f) * k }
    }

    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0)
    ctx.fillStyle = c.wash
    ctx.fillRect(0, 0, cw, ch)

    // Row lines through the camera frame.
    ctx.strokeStyle = c.rivet
    ctx.lineWidth = 1.2
    ctx.setLineDash([ 6, 6 ])
    ROWS.forEach((y) => {
      const a = toScreen(FIELD_X0, y), b = toScreen(FIELD_X1, y)
      ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke()
    })
    ctx.setLineDash([])

    // The footprint the robot acts on.
    ctx.strokeStyle = c.teal
    ctx.globalAlpha = 0.6
    ctx.setLineDash([ 3, 4 ])
    ctx.strokeRect(CAM_PAD * k, CAM_PAD * k, 2 * CAM_HALF * k, (CAM_FAR - CAM_NEAR) * k)
    ctx.setLineDash([])
    ctx.globalAlpha = 1

    // Plants, drawn in a frame scaled to the camera (k CSS px per world unit).
    const lw = 1.6 / k
    const near = (p) => this.inView(p.x, p.y, CAM_PAD + 4)
    const plants = (list, draw) => list.filter(near).forEach((p) => {
      const { sx, sy } = toScreen(p.x, p.y)
      ctx.setTransform(this.dpr * k, 0, 0, this.dpr * k, this.dpr * sx, this.dpr * sy)
      draw(p)
    })
    plants(this.crops, (p) => this.drawCrop(ctx, 0, 0, p.rot - r.heading, 1, lw))
    plants(this.weeds, (w) => this.drawWeed(ctx, 0, 0, w.rot - r.heading, this.weedScale(w), lw))

    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0)
    if (r.mode === "treat" && r.target) {
      const { sx, sy } = toScreen(r.target.x, r.target.y)
      const t = r.target.dying
      ctx.globalAlpha = 1 - t * 0.7
      ctx.fillStyle = c.mint
      ctx.beginPath(); ctx.arc(sx, sy, (1 + t * 3) * k, 0, Math.PI * 2); ctx.fill()
      ctx.globalAlpha = 1
    }
    this.crops.filter((p) => this.inView(p.x, p.y, 1)).forEach((p) => {
      const { sx, sy } = toScreen(p.x, p.y)
      this.drawBox(ctx, sx, sy, 3.8 * k, "crop", p.conf, true, false)
    })
    this.weeds.filter((w) => (!w.dying || w === r.target) && this.inView(w.x, w.y, 1)).forEach((w) => {
      const { sx, sy } = toScreen(w.x, w.y)
      this.drawBox(ctx, sx, sy, 3.2 * k, "weed", w.conf, true, w === r.target)
    })

    // Viewfinder corners and a plain "simulated" tag.
    ctx.strokeStyle = c.ink
    ctx.lineWidth = 1.5
    const m = 8, len = 12
    ;[ [ m, m, 1, 1 ], [ cw - m, m, -1, 1 ], [ m, ch - m, 1, -1 ], [ cw - m, ch - m, -1, -1 ] ].forEach(([ x, y, dx, dy ]) => {
      ctx.beginPath(); ctx.moveTo(x, y + dy * len); ctx.lineTo(x, y); ctx.lineTo(x + dx * len, y); ctx.stroke()
    })
    ctx.font = `500 12px ${c.mono}`
    ctx.fillStyle = c.muted
    ctx.textBaseline = "top"
    ctx.fillText("SIMULATED", m + 8, m + 6)
  }

  weedScale(w) {
    return Math.min(1, 0.3 + w.age / 0.5) * (1 - (w.dying || 0))
  }

  drawCrop(ctx, x, y, rot, scale, lw) {
    const c = this.c
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(rot)
    ctx.scale(scale, scale)
    ctx.lineWidth = lw / scale
    ctx.fillStyle = c.mint
    ctx.strokeStyle = c.teal
    for (let i = 0; i < 4; i++) {
      ctx.save()
      ctx.rotate(i * Math.PI / 2)
      ctx.beginPath()
      ctx.ellipse(1.55, 0, 1.45, 0.85, 0, 0, Math.PI * 2)
      ctx.fill(); ctx.stroke()
      ctx.restore()
    }
    ctx.fillStyle = c.teal
    ctx.beginPath(); ctx.arc(0, 0, 0.55, 0, Math.PI * 2); ctx.fill()
    ctx.restore()
  }

  drawWeed(ctx, x, y, rot, scale, lw) {
    if (scale <= 0.01) return
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(rot)
    ctx.scale(scale, scale)
    ctx.lineWidth = lw / scale
    ctx.lineCap = "round"
    ctx.strokeStyle = this.c.ink
    ctx.beginPath()
    const arms = [ 2.3, 1.6, 2.1, 1.4, 2.4, 1.7, 1.9 ]
    arms.forEach((len, i) => {
      const a = i / arms.length * Math.PI * 2
      ctx.moveTo(0, 0)
      ctx.lineTo(Math.cos(a) * len, Math.sin(a) * len)
    })
    ctx.stroke()
    ctx.restore()
  }

  drawRobot(ctx, lw) {
    const c = this.c
    const r = this.robot
    const px = lw / 1.4
    ctx.save()
    ctx.translate(r.x, r.y)
    ctx.rotate(r.heading)

    // Camera footprint and field of view.
    ctx.fillStyle = c.teal
    ctx.globalAlpha = 0.07
    ctx.fillRect(CAM_NEAR, -CAM_HALF, CAM_FAR - CAM_NEAR, 2 * CAM_HALF)
    ctx.globalAlpha = 0.85
    ctx.strokeStyle = c.teal
    ctx.lineWidth = lw
    ctx.setLineDash([ 3 * px, 3 * px ])
    ctx.strokeRect(CAM_NEAR, -CAM_HALF, CAM_FAR - CAM_NEAR, 2 * CAM_HALF)
    ctx.beginPath()
    ctx.moveTo(6.8, 0); ctx.lineTo(CAM_FAR, -CAM_HALF)
    ctx.moveTo(6.8, 0); ctx.lineTo(CAM_FAR, CAM_HALF)
    ctx.globalAlpha = 0.35
    ctx.stroke()
    ctx.setLineDash([])
    ctx.globalAlpha = 1

    // Wheels, body, camera.
    ctx.fillStyle = c.ink
    ;[ [ -4, -5.9 ], [ 4, -5.9 ], [ -4, 5.9 ], [ 4, 5.9 ] ].forEach(([ fx, ly ]) => {
      this.roundRect(ctx, fx - 1.8, ly - 0.95, 3.6, 1.9, 0.5); ctx.fill()
    })
    ctx.fillStyle = c.surface
    ctx.strokeStyle = c.ink
    ctx.lineWidth = lw * 1.15
    this.roundRect(ctx, -6, -4.8, 12, 9.6, 1.6)
    ctx.fill(); ctx.stroke()
    ctx.beginPath(); ctx.moveTo(-3, -2.6); ctx.lineTo(2, -2.6); ctx.moveTo(-3, 2.6); ctx.lineTo(2, 2.6); ctx.stroke()
    ctx.fillStyle = c.ink
    this.roundRect(ctx, 5.2, -1.4, 1.8, 2.8, 0.4); ctx.fill()
    ctx.fillStyle = r.mode === "drive" ? c.teal : c.mint
    ctx.beginPath(); ctx.arc(-3.2, 0, 1, 0, Math.PI * 2); ctx.fill()
    ctx.restore()
  }

  drawZap(ctx, r, target, px) {
    const t = target.dying
    const cx = r.x + Math.cos(r.heading) * 6.8, cy = r.y + Math.sin(r.heading) * 6.8
    ctx.save()
    ctx.strokeStyle = this.c.teal
    ctx.lineWidth = 2 * px
    ctx.globalAlpha = 0.9 * (1 - t * 0.6)
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(target.x, target.y); ctx.stroke()
    ctx.fillStyle = this.c.mint
    ctx.globalAlpha = 0.85 * (1 - t * 0.7)
    ctx.beginPath(); ctx.arc(target.x, target.y, 1.2 + t * 3.2, 0, Math.PI * 2); ctx.fill()
    ctx.restore()
  }

  // A detection box (centre sx, sy, half-size h, CSS px) with an optional label chip.
  drawBox(ctx, sx, sy, h, kind, score, label, active) {
    const c = this.c
    const weed = kind === "weed"
    ctx.save()
    ctx.strokeStyle = weed ? c.ink : c.teal
    ctx.lineWidth = active ? 2 : weed ? 1.5 : 1.2
    if (!weed) ctx.setLineDash([ 4, 3 ])
    ctx.strokeRect(sx - h, sy - h, 2 * h, 2 * h)
    ctx.setLineDash([])
    if (label) {
      const text = `${kind} ${score.toFixed(2)}`
      ctx.font = `500 12px ${c.mono}`
      ctx.textBaseline = "middle"
      const tw = ctx.measureText(text).width
      const bx = sx - h
      const by = sy - h - 16 < 0 ? sy + h : sy - h - 16
      if (weed) {
        ctx.fillStyle = c.ink
        ctx.fillRect(bx - 0.75, by, tw + 8, 16)
        ctx.fillStyle = c.paper
      } else {
        ctx.fillStyle = c.surface
        ctx.globalAlpha = 0.85
        ctx.fillRect(bx - 0.6, by, tw + 8, 16)
        ctx.globalAlpha = 1
        ctx.fillStyle = c.teal
      }
      ctx.fillText(text, bx + 3.5, by + 8.5)
    }
    ctx.restore()
  }

  roundRect(ctx, x, y, w, h, rad) {
    ctx.beginPath()
    if (ctx.roundRect) ctx.roundRect(x, y, w, h, rad)
    else ctx.rect(x, y, w, h)
  }
}
