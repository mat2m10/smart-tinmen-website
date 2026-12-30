Rails.application.routes.draw do
  get "up" => "rails/health#show", as: :rails_health_check
  root "pages#home"
  get "privacy" => "pages#privacy", as: :privacy
  get "sitemap.xml" => "pages#sitemap", format: false, defaults: { format: "xml" }, as: :sitemap
  # Case-study pages (ST-6): lowercase-kebab slugs only, no format.
  get "work/:slug" => "work#show", as: :work, constraints: { slug: CaseStudy::SLUG }, format: false
  # Cookie-free aggregate counter (ST-16): POST {"key": "..."}, answers 204.
  post "count" => "counts#create", as: :count

  # Household app: private, not linked from the public site.
  get "household/login" => "household/sessions#new", as: :household_login
  get "auth/google_oauth2/callback" => "household/sessions#create"
  get "auth/failure" => "household/sessions#failure"
  delete "household/logout" => "household/sessions#destroy", as: :household_logout

  namespace :household do
    root "chores#index"
    resources :chores, except: %i[index show] do
      member do
        post :complete
        post :claim
        post :assign
        post :someday
        delete :someday, action: :undo_someday
      end
    end

    get "agenda" => "agenda#show", as: :agenda
    get "members" => "members#index", as: :members
    get "join/:token" => "invites#show", as: :join
    resource :invite, only: :create
    resources :homes, only: :create
    resource :profile, only: %i[show update]
    get "avatars/:id" => "avatars#show", as: :avatar
    resources :lists, only: %i[index show create destroy] do
      resources :items, controller: "list_items", only: %i[create update destroy] do
        delete :ticked, on: :collection, action: :clear
      end
    end
    resources :completions, path: "done", only: %i[index update destroy]
    resources :notes, only: %i[index create destroy]
    resource :push_subscription, only: %i[create destroy]
    get "manifest.webmanifest" => "pwa#manifest", as: :manifest
    get "service-worker.js" => "pwa#service_worker", as: :service_worker
    get "calendar.ics" => "calendars#show", as: :calendar
    resources :attachments, only: :show

    namespace :api, defaults: { format: :json } do
      resources :chores, only: %i[index create update] do
        post :complete, on: :member
      end
      get "completions" => "completions#index"
      get "events" => "events#index"
      resources :notes, only: %i[index create]
      resources :attachments, only: %i[show update]
      resources :lists, only: %i[index create]
      post "push" => "pushes#create"
    end
  end
end
