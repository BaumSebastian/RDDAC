// Shows the note of a .video-frame when its video cannot be loaded, for example because the
// connection to the video server is blocked or the browser supports none of the sources.
(function () {
  var WAIT_AFTER_PLAY_MS = 10000;

  function setUp(frame) {
    var video = frame.querySelector("video");
    var note = frame.querySelector(".video-unavailable");
    if (!video || !note || frame.dataset.videoNote) return;
    frame.dataset.videoNote = "ready";
    var timer = null;

    function show(final) {
      note.hidden = false;
      frame.classList.add("is-unavailable");
      if (final) video.controls = false; // nothing to control without a source
    }
    function hide() {
      clearTimeout(timer);
      note.hidden = true;
      frame.classList.remove("is-unavailable");
      video.controls = true;
    }
    function noSource() {
      if (video.networkState === HTMLMediaElement.NETWORK_NO_SOURCE) show(true);
    }

    // The browser reports a failed source on the <source> element, the last one after all have failed.
    var sources = video.querySelectorAll("source");
    if (sources.length) sources[sources.length - 1].addEventListener("error", function () { show(true); });
    video.addEventListener("error", function () { show(true); });
    video.addEventListener("loadedmetadata", hide);
    video.addEventListener("playing", hide);
    // A connection that neither answers nor fails: say so when the reader pressed play and nothing arrived.
    video.addEventListener("play", function () {
      clearTimeout(timer);
      timer = setTimeout(function () { if (video.readyState < 2) show(false); }, WAIT_AFTER_PLAY_MS);
    });
    // The sources may have failed before this script ran.
    noSource();
    setTimeout(noSource, 1500);
  }

  function setUpAll() {
    document.querySelectorAll(".video-frame").forEach(setUp);
  }

  // Material for MkDocs replaces the page content on navigation and announces it on document$.
  if (typeof document$ !== "undefined") document$.subscribe(setUpAll);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", setUpAll);
  else setUpAll();
})();
