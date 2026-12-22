function toggleNewsDetail(button) {
    var entry = document.getElementById(button.getAttribute('aria-controls'));
    entry.hidden = !entry.hidden;
    button.setAttribute('aria-expanded', String(!entry.hidden));
}

async function copyBibtex(button) {
    var text = button.parentElement.querySelector('code').textContent;
    var copied = false;
    button.disabled = true;
    try {
        if (navigator.clipboard && window.isSecureContext) {
            await navigator.clipboard.writeText(text);
            copied = true;
        }
    } catch (error) {
        copied = false;
    }
    if (!copied) {
        // Fallback for local previews and browsers without the Clipboard API.
        var textarea = document.createElement('textarea');
        textarea.value = text;
        textarea.setAttribute('readonly', '');
        textarea.style.cssText = 'position: fixed; opacity: 0; pointer-events: none;';
        document.body.appendChild(textarea);
        try {
            textarea.select();
            copied = document.execCommand('copy');
        } catch (error) {
            copied = false;
        } finally {
            textarea.remove();
        }
    }
    button.disabled = false;
    button.focus();
    button.textContent = copied ? 'Copied!' : 'Copy failed';
    button.setAttribute('aria-label', copied ? 'BibTeX copied to clipboard' : 'Copy failed. Select the BibTeX text and copy manually.');
    setTimeout(function() {
        button.textContent = 'Copy';
        button.setAttribute('aria-label', 'Copy BibTeX to clipboard');
    }, 2000);
}
