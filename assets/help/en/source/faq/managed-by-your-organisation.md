# Managed by your organisation

## Common questions

- Why does Settings say that my organisation has set up parts of Qube?
- Why can't I change or delete a connection?
- Why can't I use the built-in engine, or a server of my own?
- Why does Qube say that an address isn't allowed?
- Can my organisation read my chats?
- What is the record of requests to servers?
- What does "Your organisation's settings for Qube can't be used" mean?

## What it is

A company, school or other organisation can set up Qube on its computers with a file that only an administrator can write. If yours does, **Settings → AI & Models** says so at the top, with its name and what is restricted. Without such a note, nothing here concerns you.

## What you can and can't change

| Set up by your organisation | What you can do |
|---|---|
| **A connection** to its model server | Use it, and test it. You can enter your own **Key** if Qube asks for one, delete it again with **Delete your key**, and choose the **Model** if your organisation left that open |
| **Use your system's certificates everywhere** | Nothing: the switch is fixed |
| **Its license** | Nothing: it counts in place of your own, which stays saved |
| **Where the first models come from** | Nothing to do: Qube copies them from there |

At the first start, Qube suggests your organisation's server. **Choose models for this computer** shows the models that Qube can run itself. If you already used the built-in engine, you stay there unless your organisation has switched it off.

## Restrictions

Your organisation can also decide that:

- chats use **only servers**, or **only the built-in engine**;
- **connections of your own** can't be used. Those that you had stay saved and come back when the restriction ends;
- **only certain addresses** can be used, for LM Studio and Ollama on this computer as well;
- servers on other computers need an address that starts with `https://`.

If a chat says that nothing was sent because an address isn't allowed, choose another connection in **Settings → AI & Models**. If none is left, ask whoever looks after your computer.

## Can your organisation read your chats?

- **Your chats, memories and Library** stay on this computer. Qube has no function that sends them to your organisation.
- **A model server gets your messages** and what a reply needs, as described in [Connect to a company or cloud model](connect-to-a-company-or-cloud-model.md). If your organisation runs the server, it decides what is kept there.
- **Qube usually asks** before the first message goes to a server elsewhere. Your organisation can answer that for its own server. A line in the chat then tells you where your messages go.
- Whoever looks after your computer may be able to read files on it, as with any program. Your organisation can tell you what it does.

## The record of requests to servers

If your organisation wants it, Qube writes one line for each request to a model server: when, to which server and model, what for, how much was sent and received, and whether it worked. **Your messages, the replies and your keys aren't in it.** The notice in **Settings → AI & Models** says so when there is such a record.

The file is `inference_egress.jsonl`. To see it, choose **Open logs folder** in **Settings → Privacy & data**. Qube doesn't send it anywhere. Your organisation may collect it by other means.

## When something is wrong

| Message | What it means |
|---|---|
| **Your organisation's settings for Qube can't be used** | They have a mistake, so none of them counts. Send the message to whoever looks after your computer |
| **Somebody who isn't an administrator could have written them** | Qube ignores the settings to protect you. An administrator has to correct the file's rights |
| **The connection that Qube used isn't available any more** | Your organisation has taken back the server that answered your chats, or doesn't allow it any more. Nothing is sent until you choose another one under **Connection** |
| **Your organisation's license has expired** | It is in **Settings → License**. Tell whoever looks after your computer. You can go on working, but what the license unlocks is off |
| **They are not enforced on this device** | The restrictions need a Qube Team license that is missing or has expired. You can go on working |

**Copy report** on the same page copies the details for whoever helps you, without keys and without your chats. Changes by your organisation count after you quit and restart Qube.

## For administrators

The guide [Managed configuration](https://github.com/dagaza/Qube/blob/main/docs/managed-configuration.md) describes how to set up Qube for others.

## Also called

settings set up by my organisation, organisation has set up parts of Qube, managed settings, company policy, group policy, administrator, IT department, school computer, work computer, restricted, locked setting, grayed out, greyed out, not allowed, egress record, MDM, Intune

## Related

- [Connect to a company or cloud model](connect-to-a-company-or-cloud-model.md) — keys, what is sent, connection test
- [AI & Models settings](../features/settings/ai-models.md) — engine, connection and model
- [License settings](../features/settings/license.md) — your own license
- [Audit session privacy](audit-session-privacy.md) — what left this computer
