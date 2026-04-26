const waitForElement = (selector, callback) => {
    if (document.querySelector(selector)) {
        callback(document.querySelector(selector));
    } else {
        setTimeout(() => waitForElement(selector, callback), 100);
    }
};

waitForElement('textarea', (textarea) => {
    textarea.addEventListener('keydown', function(e) {
        if (e.key === 'Enter' && !e.ctrlKey && !e.metaKey && !e.shiftKey) {
            e.preventDefault();
            const buttons = document.getElementsByTagName('button');
            for (let button of buttons) {
                if (button.innerText === 'Send') {
                    button.click();
                    break;
                }
            }
        } else if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
            e.preventDefault();
            const start = this.selectionStart;
            const end = this.selectionEnd;
            this.value = this.value.substring(0, start) + '\\n' + this.value.substring(end);
            this.selectionStart = this.selectionEnd = start + 1;
            this.dispatchEvent(new Event('input', { bubbles: true }));
        }
    });
});
