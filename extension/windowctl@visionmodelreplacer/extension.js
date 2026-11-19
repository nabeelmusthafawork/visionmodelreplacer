import Gio from 'gi://Gio';
import {Extension} from 'resource:///org/gnome/shell/extensions/extension.js';

const NAME = 'org.visionmodelreplacer.WindowCtl';
const PATH = '/org/visionmodelreplacer/WindowCtl';
const XML = `
<node>
  <interface name="${NAME}">
    <method name="List"><arg type="s" direction="out" name="json"/></method>
    <method name="Activate">
      <arg type="s" direction="in" name="query"/>
      <arg type="b" direction="out" name="ok"/>
    </method>
  </interface>
</node>`;

function windows() {
    return global.get_window_actors()
        .map(a => a.meta_window)
        .filter(w => w && w.get_window_type() === 0); // NORMAL windows only
}

class Api {
    List() {
        const out = windows().map(w => {
            const r = w.get_frame_rect();
            return {
                id: w.get_id(),
                title: w.get_title() ?? '',
                app: w.get_wm_class() ?? '',
                focused: w.has_focus(),
                bbox: [r.x, r.y, r.width, r.height],
            };
        });
        return JSON.stringify(out);
    }

    // query: window id, or case-insensitive substring of title / wm_class
    Activate(query) {
        const q = query.toLowerCase();
        const match = windows().find(w =>
            String(w.get_id()) === q ||
            (w.get_title() ?? '').toLowerCase().includes(q) ||
            (w.get_wm_class() ?? '').toLowerCase().includes(q));
        if (!match)
            return false;
        match.activate(global.get_current_time());
        return true;
    }
}

export default class WindowCtl extends Extension {
    enable() {
        this._dbus = Gio.DBusExportedObject.wrapJSObject(XML, new Api());
        this._dbus.export(Gio.DBus.session, PATH);
        this._owner = Gio.bus_own_name_on_connection(
            Gio.DBus.session, NAME, Gio.BusNameOwnerFlags.NONE, null, null);
    }

    disable() {
        if (this._owner) {
            Gio.bus_unown_name(this._owner);
            this._owner = null;
        }
        this._dbus?.unexport();
        this._dbus = null;
    }
}
