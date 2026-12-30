require "application_system_test_case"
require_relative "../support/household_system_helper"

class HouseholdFormTest < ApplicationSystemTestCase
  include HouseholdSystemHelper

  test "everything needed for a plain chore is on the screen at once" do
    visit new_household_chore_url
    assert_selector ".hh-options > summary"
    assert_no_field "Every how many"
    [ "chore_title", "chore_who_label", "chore_due_on", "chore_area_label" ].map { |id| edges("##{id}")[1] }.then { |tops| assert_equal tops.sort, tops }
    assert_operator edges(".hh-form input[type=submit]").last, :<=, 844, "Add is below the fold"

    phone(375, 667)
    assert_operator edges(".hh-who .hh-chips").last, :<=, 667, "Who will do it is below the fold"
  end

  test "with many categories Add still shows, and the folded part is called More options" do
    phone(390, 844)
    %w[Administration-at-home Gardening Grandparents Holidays Neighbourhood Pets].each { |area| homes(:ours).chores.create!(title: "x", area: area) }
    visit new_household_chore_url
    assert_operator edges(".hh-card").last, :>, 844
    assert_operator edges(".hh-form input[type=submit]").last, :<=, 844
    name = ->(selector) { find(selector, match: :first).native.accessible_name }
    assert_equal "More options", name[".hh-options > summary"]
    visit household_root_url
    assert_equal "Write or record a note", name[".hh-front-notes > summary"]
    assert_equal "Someday 6", name["details.hh-group:last-of-type > summary"].squish
  end

  test "chips are 44 px and nothing scrolls sideways, with long names and the options open" do
    users(:bob).update!(nickname: "Bartholomeus-Maximiliaan") if User.column_names.include?("nickname")
    homes(:ours).chores.create!(title: "x", area: "Arbeidsongeschiktheidsverzekeringen", due_on: Date.current)
    [ 390, 360, 320 ].each do |width|
      phone(width, 700)
      visit edit_household_chore_url(chores(:toilet))
      assert_field "Every how many"
      sizes = page.evaluate_script("[...document.querySelectorAll('.hh-form .hh-chip, .hh-form [type=submit], .hh-date input')].flatMap(e => [e.offsetWidth, e.offsetHeight])")
      assert_operator sizes.min, :>=, 43, "a chip is too small at #{width} px"
      assert_equal width, page.evaluate_script("document.documentElement.scrollWidth")
      assert_empty page.evaluate_script("(c => [...document.querySelectorAll('.hh-form *')].filter(e => e.offsetWidth && e.getBoundingClientRect().right > c + 1).map(e => e.className || e.tagName))(document.querySelector('.hh-card').getBoundingClientRect().right)")
    end
  end

  test "the chosen chip has a check mark, and choosing another moves nothing" do
    phone(320, 700)
    visit new_household_chore_url
    places = -> { page.evaluate_script("[...document.querySelectorAll('.hh-form .hh-chip')].map(c => [c.offsetLeft, c.offsetTop, c.offsetWidth, c.offsetHeight])") }
    marked = -> { page.evaluate_script("[...document.querySelectorAll('.hh-form .hh-chip')].filter(c => getComputedStyle(c, '::after').content.startsWith('\"check\"')).map(c => c.innerText)") }
    before = places.call
    assert_equal [ "Up for grabs", "Someday", "Home & repairs" ], marked.call
    find("label", text: "Bob").click
    find("button", text: "Tomorrow").click
    find("button", text: "Food").click
    assert_equal [ "Bob", "Tomorrow", "Food" ], marked.call
    assert_equal before, places.call
    assert_equal "Food", find("button", text: "Food").native.accessible_name
  end

  test "one tap for who, for the date and for the category" do
    visit new_household_chore_url
    fill_in "What needs doing", with: "Plan the surprise"
    assert_no_text "Only you see this"
    find("label", text: "Private: only I see it").click
    assert_text "Only you see this. No message is sent."
    find("button", text: "Tomorrow").click
    assert_field "Date", with: Date.tomorrow.iso8601
    assert_selector "button[aria-pressed=true]", text: "Tomorrow"
    assert_no_field "New category"
    find("button", text: "Other").click
    fill_in "New category", with: "Garden"
    click_on "Add"
    assert_selector ".hh-flash", text: "Added: Plan the surprise"
    chore = Chore.find_by!(title: "Plan the surprise")
    assert_equal [ true, users(:alice), Date.tomorrow, "Garden" ], [ chore.personal, chore.assignee, chore.due_on, chore.area ]

    visit edit_household_chore_url(chore)
    find("button", text: "Someday").click
    assert_field "Date", with: ""
    find("button", text: "Food").click
    assert_no_field "New category"
    find("label", text: "Up for grabs").click
    click_on "Save"
    assert_selector ".hh-flash", text: "Saved: Plan the surprise. It is under Someday"
    chore.reload
    assert_equal [ false, nil, nil, "Food" ], [ chore.personal, chore.assignee, chore.due_on, chore.area ]
  end

  test "Add as done adds and ticks in one tap, and Undo puts the chore on the list" do
    visit new_household_chore_url
    fill_in "What needs doing", with: "Mop the hall"
    click_on "Add as done"
    assert_selector ".hh-flash", text: "Done: Mop the hall"
    within(".hh-flash") { click_on "Undo" }
    assert_selector ".hh-flash", text: "Not done: Mop the hall"
    assert_nil Chore.find_by!(title: "Mop the hall").done_at
  end

  test "a chore without a date can be edited without being asked for one" do
    chore = homes(:ours).chores.create!(title: "Sort the photos", area: "Admin", assignee: users(:bob))
    visit edit_household_chore_url(chore)
    fill_in "What needs doing", with: "Sort the old photos"
    click_on "Save"
    assert_selector ".hh-flash", text: "Saved: Sort the old photos. It is under Someday"
    assert_equal [ "Sort the old photos", nil, users(:bob) ], [ chore.reload.title, chore.due_on, chore.assignee ]
  end

  test "a repeat without a date points at the date; a wrong number in the folded part opens it" do
    visit new_household_chore_url
    fill_in "What needs doing", with: "Water the plants"
    find(".hh-options > summary").click
    select "Weekdays (Mon–Fri)", from: "Repeats"
    assert_field "Every how many"
    assert_no_field "Keep a fixed date", exact: false
    select "Weekly", from: "Repeats"
    assert_field "Keep a fixed date", exact: false
    click_on "Add"
    assert_text "A date is needed for a task that repeats or has a time"
    assert_equal "chore_due_on", page.evaluate_script("document.activeElement.id")
    top, bottom = edges(".hh-appbar").last, edges(".hh-form-actions")[1]
    assert_operator edges("label[for=chore_due_on]")[1], :>=, top, "the date is under the app bar"
    assert_operator edges("#chore_due_on_error").last, :<=, bottom, "the message is under the buttons"
    assert_in_delta edges("#chore_title")[2], edges("#chore_due_on")[2], 1, "the date box shrinks next to its message"
    find("button", text: "Today").click

    fill_in "Every how many", with: "0"
    find(".hh-options > summary").click
    assert_no_field "Every how many"
    click_on "Add"
    assert_field "Every how many"
    assert_equal "chore_repeat_every", page.evaluate_script("document.activeElement.id")

    select "Once", from: "Repeats"
    assert_no_field "Every how many"
    click_on "Add"
    assert_selector ".hh-flash", text: "Added: Water the plants"
    assert_equal [ "none", 1 ], Chore.find_by!(title: "Water the plants").slice(:repeat_unit, :repeat_every).values
  end
end
