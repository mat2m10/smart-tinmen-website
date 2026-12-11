module PagesHelper
  # "Read the case study" for a home-page work card (CaseStudy::CARDS), only
  # when that card's page at /work/<slug> is published. Draft pages render in
  # development but are never linked, so production shows no link to a 404.
  def case_study_link(card)
    study = CaseStudy.for_card(card)
    return unless study&.published?

    tag.p(class: "st-case-link") do
      link_to work_path(study) do
        safe_join([ "Read the case study", tag.span(": #{study.title}", class: "st-sr"), " ", tag.span("→", aria: { hidden: true }) ])
      end
    end
  end
end
