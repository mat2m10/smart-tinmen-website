require "application_system_test_case"

class CaseStudyTest < ApplicationSystemTestCase
  include CaseStudyHelper

  test "a published card links to its page, and the page links back to the work section" do
    with_case_studies(valid_case_study("test-rig")) do
      visit root_url
      within "#work" do
        click_on "Read the case study"
      end
      assert_current_path "/work/test-rig"
      assert_selector "h1", text: "Test rig"
      assert_selector ".st-case-spec dd", text: "1 of 2"
      assert_selector ".st-case-private", text: /not in the public code/i

      click_on "Back to all work"
      assert_current_path "/"
      assert_selector "#work"
    end
  end

  test "the way back is easy to tap, and wrapped figures keep one even frame" do
    figures = %w[36 8 60 10 30].map { |v| { "value" => v, "label" => "Figure #{v}", "source_claim" => "C20" } }
    with_case_studies(valid_case_study("test-rig", figures: figures)) do
      visit "/work/test-rig"
      assert_operator page.evaluate_script("document.querySelector('.st-case-back a').getBoundingClientRect().height"), :>=, 24

      # Five cells never fill every row at this width. The last column and row
      # end under the frame, so no line is drawn twice there.
      overhang = page.evaluate_script(<<~JS)
        (() => {
          const frame = document.querySelector(".st-case-figures").getBoundingClientRect()
          const cells = [...document.querySelectorAll(".st-case-figures div")].map((c) => c.getBoundingClientRect())
          return {
            rows: new Set(cells.map((c) => c.top)).size,
            right: Math.max(...cells.map((c) => c.right)) - frame.right,
            bottom: Math.max(...cells.map((c) => c.bottom)) - frame.bottom
          }
        })()
      JS
      assert_operator overhang["rows"], :>, 1
      assert_in_delta 0, overhang["right"], 1
      assert_in_delta 0, overhang["bottom"], 1
    end
  end
end
