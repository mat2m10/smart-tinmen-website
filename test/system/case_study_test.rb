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
end
