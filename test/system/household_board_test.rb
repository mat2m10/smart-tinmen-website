require "application_system_test_case"
require_relative "../support/household_system_helper"

class HouseholdBoardTest < ApplicationSystemTestCase
  include HouseholdSystemHelper

  setup do
    12.times { |i| homes(:ours).chores.create!(title: "Chore #{i}", area: "Admin", due_on: Date.current + 1) }
    @last = homes(:ours).chores.create!(title: "Last one, with a title long enough to wrap over a few lines on a small phone", area: "Admin", due_on: Date.current + 2)
    visit household_root_url
  end

  test "after Done far down the page the message and Undo are on screen, and Undo works" do
    [ [ 390, 844 ], [ 375, 812 ], [ 320, 640 ] ].each do |width, height|
      phone(width, height)
      row = find("li.hh-swipe", text: @last.title)
      scroll_to row, align: :center
      assert_operator scroll_y, :>, 500
      row.click_on "Done"

      assert_selector ".hh-flash", text: "Done: Last one"
      assert_no_selector "li.hh-swipe", text: @last.title
      assert_operator scroll_y, :>, 500
      assert_message_on_screen(width, height)
      assert_selector "#hh-live", text: "Done: Last one", visible: :all

      scroll_to :bottom
      assert_operator edges(".hh-balance").last, :<=, edges(".hh-flash")[1], "the message hides the end of the page at #{width} px"

      within(".hh-flash") { click_on "Undo" }
      assert_selector "li.hh-swipe", text: @last.title
      assert_selector ".hh-flash", text: "Not done"
    end
  end

  test "the end of a message is readable, also with a 100-character title at 320 px" do
    @last.update!(title: "Ask the plumber " + "about the old tap " * 4 + "in the kitchen")
    @last.update!(title: @last.title.ljust(100, "x"))
    phone(320, 640)
    visit household_root_url
    find("li.hh-swipe", text: @last.title).click_on "Done"
    within(".hh-flash") { click_on "Undo" }
    assert_selector ".hh-flash", text: "It is back on the list"
    hidden = page.evaluate_script("(s => s.scrollHeight - s.clientHeight)(document.querySelector('.hh-flash span'))")
    assert_operator hidden, :<=, 1
    _, top, _, bottom = edges(".hh-flash")
    assert top >= 0 && bottom <= 640
    scroll_to :bottom
    assert_operator edges(".hh-balance").last, :<=, edges(".hh-flash")[1]
  end

  # Before the strip, a tap on Done hit Undo in 45 of 115 scroll positions.
  test "with a message open, whatever shows of a Done button is Done, and the last chore scrolls clear" do
    homes(:ours).chores.update_all(due_on: Date.current - 30)
    [ [ 375, 812 ], [ 390, 844 ] ].each do |width, height|
      phone(width, height)
      visit household_root_url
      find("li.hh-swipe", text: "Chore #{width == 375 ? 10 : 11}").click_on "Done"
      assert_selector ".hh-flash button", text: "Undo"

      checked, wrong = page.evaluate_script(<<~JS)
        (() => {
          const strip = document.querySelector(".hh-strip"), bar = document.querySelector(".hh-appbar"), wrong = []
          const done = [...document.querySelectorAll(".hh-chore .hh-btn--tonal")].filter(b => b.offsetWidth)
          let checked = 0
          for (let y = 0; y <= document.documentElement.scrollHeight - innerHeight; y += 3) {
            scrollTo({ top: y, behavior: "instant" })
            const top = bar.getBoundingClientRect().bottom, bottom = strip.getBoundingClientRect().top
            for (const button of done) {
              const r = button.getBoundingClientRect(), from = Math.max(r.top, top) + 1, to = Math.min(r.bottom, bottom) - 1
              if (from >= to) continue
              for (const at of [from, (from + to) / 2, to]) {
                checked++
                const hit = document.elementFromPoint((r.left + r.right) / 2, at)
                if (!button.contains(hit)) wrong.push([y, Math.round(at), hit && hit.className])
              }
            }
            for (const item of document.querySelectorAll(".hh-fab, .hh-flash"))
              if (item.getBoundingClientRect().top < bottom) wrong.push([y, "sticks out of the strip"])
          }
          return [checked, wrong.slice(0, 5)]
        })()
      JS
      assert_operator checked, :>, 500
      assert_empty wrong, "at #{width} px"

      strip = edges(".hh-strip")
      assert_equal [ 0, width, height ], strip.values_at(0, 2, 3).map(&:round)
      scroll_to :bottom
      assert_operator edges(".hh-balance").last, :<=, edges(".hh-strip")[1]
      assert_operator page.evaluate_script("(r => r.bottom)([...document.querySelectorAll('.hh-swipe')].filter(e => e.offsetHeight).pop().getBoundingClientRect())"), :<, edges(".hh-strip")[1]
    end
  end

  test "the strip keeps clear of the iPhone's home bar, and is only there with something in it" do
    page.driver.browser.execute_cdp("Emulation.setSafeAreaInsetsOverride", insets: { bottom: 34 })
    visit household_root_url
    assert_operator edges(".hh-fab").last, :<=, 844 - 34
    assert_equal 844, edges(".hh-strip").last.round
    visit household_lists_url
    assert_no_selector ".hh-strip"
  ensure
    page.driver.browser.execute_cdp("Emulation.setSafeAreaInsetsOverride", insets: {})
  end

  test "all five tabs fit on the smallest phone" do
    [ 375, 360, 359, 320 ].each do |width|
      phone(width, 640)
      visit household_root_url
      cut = page.evaluate_script("(nav => nav.scrollWidth - nav.clientWidth)(document.querySelector('.hh-nav'))")
      assert_equal 0, cut, "a tab is cut off at #{width} px"
    end
  end

  test "Hand over opens the menu, changes nothing itself, and the choice is confirmed" do
    @last.update!(assignee: users(:alice))
    visit household_root_url
    row = find("li.hh-swipe", text: @last.title)
    row.click_on "Hand over"
    assert_selector "#assign-#{@last.id}", text: "Who will do"
    assert_equal users(:alice), @last.reload.assignee

    within("#assign-#{@last.id}") { click_on "Bob" }
    assert_selector ".hh-flash", text: "Bob will do it: Last one"
    assert_selector "#hh-live", text: "Bob will do it: Last one", visible: :all
    assert_equal users(:bob), @last.reload.assignee
  end

  test "the note box is one row until tapped, and posts text, a photo and a voice note" do
    _, top, _, bottom = edges(".hh-front-notes")
    assert_operator bottom - top, :<=, 48
    assert_no_field "note[body]"

    find("summary", text: "Write or record a note").click
    fill_in "note[body]", with: "Out of soap"
    attach_file "note[photos][]", file_fixture("photo.jpg"), make_visible: true
    assert_selector ".hh-previews img"
    click_on "Voice"
    assert_text(/Recording… 0:0[1-9]/)
    click_on "Post" # while still recording: stops, then sends
    assert_selector ".hh-flash", text: "Note added"

    note = Note.last
    assert_equal "Out of soap", note.body
    assert_equal %w[photo voice], note.attachments.map(&:kind).sort
    assert_current_path household_root_path
  end

  test "rows are short, their buttons are 44 px, and Add is never over Done" do
    homes(:ours).chores.update_all(assignee_id: users(:bob).id)
    @last.update!(assignee: users(:alice), title: "Ask about the dripping tap and whether the old valve under the kitchen sink needs replacing as well ok")
    homes(:ours).chores.find_by!(title: "Chore 0").update!(assignee: nil)
    [ [ 390, 844 ], [ 375, 812 ], [ 320, 640 ] ].each do |width, height|
      phone(width, height)
      visit household_root_url
      row = find("li.hh-swipe", text: "Chore 11")
      assert_operator row.evaluate_script("this.offsetHeight"), :<=, 76 if width == 390

      sizes = page.evaluate_script("[...document.querySelectorAll('.hh-chore-actions > button, .hh-chore-actions > form > button')].filter(b => b.offsetWidth).map(b => [b.offsetWidth, b.offsetHeight])")
      assert_operator sizes.flatten.min, :>=, 44, "a button is too small at #{width} px"
      # The page only scrolls up and down, so side by side is never over.
      done_left = page.evaluate_script("Math.min(...[...document.querySelectorAll('.hh-btn--tonal')].filter(b => b.offsetWidth && b.innerText.includes('Done')).map(b => b.getBoundingClientRect().left))")
      assert_operator edges(".hh-fab")[2], :<=, done_left, "Add can cover Done at #{width} px"
      assert_equal width, page.evaluate_script("document.documentElement.scrollWidth")
      spilled = page.evaluate_script("[...document.querySelectorAll('.hh-chore')].filter(row => [...row.querySelectorAll('.hh-chore-title, .hh-chore-meta, .hh-chore-actions > *')].some(e => e.offsetWidth && e.getBoundingClientRect().right > row.getBoundingClientRect().right)).length")
      assert_equal 0, spilled, "something sticks out of a row at #{width} px"
    end
  end

  test "one tap moves an overdue chore to Someday, and Undo brings it back" do
    12.times { |i| homes(:ours).chores.create!(title: "Old #{i}", area: "Admin", due_on: Date.current - 30, assignee: [ users(:alice), users(:bob), nil ][i % 3]) }
    { 390 => 844, 320 => 640 }.each do |width, height|
      phone(width, height)
      visit household_root_url
      assert_no_text_under_controls("the overdue rows at #{width} px")
      assert_equal width, page.evaluate_script("document.documentElement.scrollWidth")
      sizes = page.evaluate_script("[...document.querySelectorAll('.hh-chore--wide .hh-chore-actions > button, .hh-chore--wide .hh-chore-actions > form > button')].map(b => [b.offsetWidth, b.offsetHeight, b.getBoundingClientRect().left])")
      assert_operator sizes.map { |w, h, _| [ w, h ] }.flatten.min, :>=, 44, "a button is too small at #{width} px"
      heights = page.evaluate_script("[...document.querySelectorAll('.hh-chore--wide')].map(e => e.offsetHeight)")
      assert_operator heights.max, :<=, 110, "an overdue row is too tall at 390 px" if width == 390

      row = find("li.hh-swipe", text: "Old 9")
      scroll_to row, align: :center
      before = scroll_y
      row.find("button", text: "Someday").click
      assert_selector ".hh-flash", text: "Moved to Someday: Old 9"
      assert_message_on_screen(width, height)
      assert_in_delta before, scroll_y, 130
      within(".hh-flash") { click_on "Undo" }
      assert_selector ".hh-flash", text: "Date is back: Old 9"
      assert_selector ".hh-group--overdue li.hh-swipe", text: "Old 9"
    end
  end

  test "a free overdue chore has its buttons on one line, and its circle opens the menu" do
    chore = homes(:ours).chores.create!(title: "Buy light bulbs", area: "Admin", due_on: Date.current - 30)
    [ 390, 375, 320 ].each do |width|
      phone(width, 700)
      visit household_root_url
      tops = page.evaluate_script("[...document.querySelector('.hh-group--overdue').querySelectorAll('.hh-chore-actions > button, .hh-chore-actions > form > button')].map(b => b.getBoundingClientRect().top)")
      assert_equal [ 4, 1 ], [ tops.size, tops.uniq.size ], "the buttons wrap at #{width} px"
    end
    circle = find("button[popovertarget='assign-#{chore.id}']")
    assert_equal "Who will do this? Now: up for grabs", circle.native.accessible_name
    circle.click
    within("#assign-#{chore.id}") { click_on "Bob" }
    assert_selector ".hh-flash", text: "Bob"
    assert_equal users(:bob), chore.reload.assignee
  end

  test "a long word or a pasted link never runs under the buttons beside it" do
    Chore.delete_all
    long = [ "Verzekeringsmaatschappij bellen", "Arbeidsongeschiktheidsverzekering", "https://www.example.com/a-very-long-path/without_any_spaces/to/break/on?item=1234567890&size=large" ]
    list = homes(:ours).lists.create!(name: "Groceries")
    long.each do |title|
      [ users(:bob), users(:alice), nil ].each { |owner| homes(:ours).chores.create!(title: title, area: "Admin", due_on: Date.current, assignee: owner) }
      homes(:ours).chores.create!(title: title, area: "Admin", due_on: Date.current, assignee: users(:bob)).complete!(users(:bob))
      list.items.create!(body: title, added_by: users(:bob))
      list.items.create!(body: title, added_by: users(:bob), checked_at: Time.current)
    end

    { household_root_url => 9, household_agenda_url => 9, household_completions_url => 3, household_list_url(list) => 6 }.each do |url, rows|
      [ 320, 360, 375, 390, 430 ].each do |width|
        phone(width, 800)
        visit url
        assert_selector ".hh-chore, .hh-agenda-item, .hh-item", count: rows
        assert_no_text_under_controls("#{url} at #{width} px")
        assert_equal width, page.evaluate_script("document.documentElement.scrollWidth"), "#{url} scrolls sideways at #{width} px"
      end
    end

    phone(320, 640)
    visit household_root_url
    first(".hh-chore--side", text: long.last).click_on "Done"
    assert_selector ".hh-flash", text: "Done: https"
    assert_no_text_under_controls("the message bar")
  end

  test "white initials reach 4.5:1 in every colour, field borders 3:1, and a focused file picker shows a ring" do
    (User::COLORS.keys + [ nil ]).each do |color|
      users(:alice).update!(color: color)
      visit household_profile_url
      assert_operator contrast(css_color(".hh-me-link .hh-avatar", "backgroundColor"), [ 1, 1, 1 ]), :>=, 4.5, "initial on #{color || "no colour"}"
    end
    assert_operator contrast(css_color("#user_nickname", "borderTopColor"), [ 1, 1, 1 ]), :>=, 3

    visit household_notes_url
    find("textarea[name='note[body]']").send_keys(:tab)
    assert_equal "note[photos][]", page.evaluate_script("document.activeElement.name")
    assert_equal "solid", page.evaluate_script("getComputedStyle(document.activeElement.closest('label')).outlineStyle")
  end

  private

  # Measures the letters themselves: a word that runs out of its box does not
  # make the box any wider.
  def assert_no_text_under_controls(where)
    overlaps = page.evaluate_script(<<~JS)
      [...document.querySelectorAll(".hh-chore, .hh-agenda-item, .hh-item, .hh-flash")].flatMap(row => {
        const controls = [...row.querySelectorAll(".hh-chore-actions > *:not([popover]), .hh-agenda-time, .hh-agenda-item > .hh-avatar, .hh-agenda-item > .hh-free, .hh-item-by, .hh-icon-btn, .hh-flash form button")]
        return [...row.querySelectorAll(".hh-chore-title, .hh-chore-meta, .hh-item-body, .hh-flash > span")].flatMap(text => {
          const range = document.createRange()
          range.selectNodeContents(text)
          return [...range.getClientRects()].flatMap(a => controls.map(c => c.getBoundingClientRect())
            .filter(b => b.width && a.left < b.right - 1 && b.left < a.right - 1 && a.top < b.bottom - 1 && b.top < a.bottom - 1)
            .map(b => `${text.textContent.trim().slice(0, 20)}: ${Math.round(a.right - b.left)} px`))
        })
      })
    JS
    assert_empty overlaps, "text runs under a control on #{where}"
  end

  # Red, green and blue from 0 to 1; Chrome writes a mixed colour as "color(srgb ...)".
  def css_color(selector, property)
    value = page.evaluate_script("getComputedStyle(document.querySelector(#{selector.to_json})).#{property}")
    numbers = value.scan(/[\d.]+/).first(3).map(&:to_f)
    value.start_with?("rgb") ? numbers.map { |number| number / 255 } : numbers
  end

  # WCAG 2 contrast ratio.
  def contrast(*colors)
    light = colors.map do |rgb|
      r, g, b = rgb.map { |c| c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055)**2.4 }
      0.2126 * r + 0.7152 * g + 0.0722 * b + 0.05
    end
    light.max / light.min
  end

  def assert_message_on_screen(width, height)
    left, top, right, bottom = edges(".hh-flash")
    assert left >= 0 && top >= 0 && right <= width && bottom <= height, "message off screen at #{width} px"
    assert_operator left, :>=, edges(".hh-fab")[2], "message overlaps the Add button at #{width} px"
    _, undo_top, _, undo_bottom = edges(".hh-flash button")
    assert_operator undo_bottom - undo_top, :>=, 44
  end
end
