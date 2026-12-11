# Case-study pages /work/<slug> (ST-6). Content comes from config/case_studies
# (see CaseStudy). Like PagesController: no session, no cookie, the app-wide
# self-only Content Security Policy. Content only changes on deploy, so pages
# are publicly cacheable for an hour and their ETag changes with every deploy.
# No Last-Modified: `updated` is the content date and does not change when a
# deploy changes the layout or the asset digests, so a client revalidating
# with If-Modified-Since alone could keep a stale page. The ETag covers both.
class WorkController < ApplicationController
  include Sessionless

  def show
    study = CaseStudy.find_by_slug(params[:slug])
    raise ActionController::RoutingError, "Not Found" unless study && visible?(study)
    return redirect_to(work_path(study), status: :moved_permanently) if study.slug != params[:slug]

    @case_study = study
    expires_in 1.hour, public: true
    fresh_when etag: [ study.digest, Rails.application.config.assets.version, Rails.application.config.x.deploy_tag ],
               public: true
  end

  private

  def visible?(study)
    study.published? || Rails.application.config.x.case_studies.show_unpublished
  end
end
